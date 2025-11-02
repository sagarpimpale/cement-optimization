import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import the optimization modules
from raw_materials_grinding import RawMaterialGrindingOptimizer
from Clinker_Optimization import ClinkerOptimizer
from Quality_Control import QualityControlSystem
from Alternative_Fuels_Optimization import AlternativeFuelsOptimizer
from plant_utilities import PlantUtilitiesOptimizer
import google.generativeai as genai  # Add this import for Gemini

# Page configuration
st.set_page_config(
    page_title="Cement Plant AI Optimization Platform",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem;
        background: linear-gradient(90deg, #f0f2f6, #ffffff);
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
    }
    .alert-success {
        padding: 0.75rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        border-radius: 0.375rem;
        margin: 1rem 0;
    }
    .alert-warning {
        padding: 0.75rem;
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        border-radius: 0.375rem;
        margin: 1rem 0;
    }
    .alert-danger {
        padding: 0.75rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        border-radius: 0.375rem;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0 0;
        color: #1f77b4;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'optimizers_initialized' not in st.session_state:
    st.session_state.optimizers_initialized = False
    st.session_state.optimizers = {}

# Add session state for raw materials AI control
if 'raw_materials_ai_enabled' not in st.session_state:
    st.session_state.raw_materials_ai_enabled = False
if 'raw_materials_history' not in st.session_state:
    st.session_state.raw_materials_history = []
if 'raw_materials_last_adjustment' not in st.session_state:
    st.session_state.raw_materials_last_adjustment = ""
if 'raw_materials_target_blaine' not in st.session_state:
    st.session_state.raw_materials_target_blaine = 3500
if 'raw_materials_tolerance' not in st.session_state:
    st.session_state.raw_materials_tolerance = 100
if 'raw_materials_current_energy' not in st.session_state:
    st.session_state.raw_materials_current_energy = 78.0
if 'raw_materials_api_key' not in st.session_state:
    st.session_state.raw_materials_api_key = os.getenv('GEMINI_API_KEY')

def initialize_optimizers():
    """Initialize all optimization modules"""
    if not st.session_state.optimizers_initialized:
        with st.spinner("Initializing AI Optimization Modules..."):
            api_key = os.getenv('GEMINI_API_KEY')
            
            st.session_state.optimizers = {
                'raw_materials': RawMaterialGrindingOptimizer(api_key),
                'clinker': ClinkerOptimizer(api_key),
                'quality': QualityControlSystem(api_key),
                'alt_fuels': AlternativeFuelsOptimizer(api_key),
                'utilities': PlantUtilitiesOptimizer(api_key)
            }
            st.session_state.optimizers_initialized = True

def get_raw_materials_ai_adjustment(current_blaine, target_blaine, feed_rate, mill_load, 
                                     limestone_purity, moisture_content, hardness_index,
                                     current_energy, model_name):
    """Use Gemini to determine raw materials process adjustments for ALL parameters"""
    try:
        genai.configure(api_key=st.session_state.raw_materials_api_key)
        model = genai.GenerativeModel(model_name)
        
        prompt = f"""You are an expert raw materials grinding process control engineer managing a cement plant raw mill system. 

Current System Status:
- Current Blaine Fineness: {current_blaine:.0f} cm²/g
- Target Blaine Fineness: {target_blaine:.0f} cm²/g
- Feed Rate: {feed_rate:.1f} tons/hr
- Mill Load: {mill_load:.1f}%
- Limestone Purity: {limestone_purity:.1f}%
- Moisture Content: {moisture_content:.1f}%
- Material Hardness Index: {hardness_index:.1f}
- Current Energy Consumption: {current_energy:.1f} kWh/t

Your task: Analyze the system and provide adjustments to ALL controllable parameters to reach the target Blaine fineness while minimizing energy use.

Controllable Parameters and Rules:
1. FEED_RATE (35-70 tons/hr): Higher = coarser grind, Lower = finer grind. Max change: ±5 tons/hr per step
2. MILL_LOAD (60-95%): Optimal range 75-85%. Affects grinding efficiency. Max change: ±3% per step
3. LIMESTONE_PURITY (80-95%): Can be controlled through raw material selection/blending. Max change: ±2% per step
4. MOISTURE_CONTENT (1-8%): Can be controlled through drying. Lower is better for grinding. Max change: ±0.5% per step
5. HARDNESS_INDEX (6-18): Can be adjusted through raw material mix. Lower is easier to grind. Max change: ±1.0 per step

Optimization Goals:
- Achieve target Blaine fineness (±50 cm²/g tolerance)
- Minimize energy consumption (target: < 80 kWh/t)
- Maintain stable mill operation (mill load 75-85%)
- Consider all parameter interactions

Respond ONLY in this exact format (no additional text):
FEED_RATE: [number between 35-70]
MILL_LOAD: [number between 60-95]
LIMESTONE_PURITY: [number between 80-95]
MOISTURE_CONTENT: [number between 1-8]
HARDNESS_INDEX: [number between 6-18]
REASON: [brief one-line explanation of the strategy]"""

        response = model.generate_content(prompt)
        text = response.text.strip()
        
        # Parse response with defaults
        adjustments = {
            'feed_rate': feed_rate,
            'mill_load': mill_load,
            'limestone_purity': limestone_purity,
            'moisture_content': moisture_content,
            'hardness_index': hardness_index,
            'reason': "AI adjustment"
        }
        
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if 'FEED_RATE:' in line:
                adjustments['feed_rate'] = float(line.split('FEED_RATE:')[1].strip())
            elif 'MILL_LOAD:' in line:
                adjustments['mill_load'] = float(line.split('MILL_LOAD:')[1].strip())
            elif 'LIMESTONE_PURITY:' in line:
                adjustments['limestone_purity'] = float(line.split('LIMESTONE_PURITY:')[1].strip())
            elif 'MOISTURE_CONTENT:' in line:
                adjustments['moisture_content'] = float(line.split('MOISTURE_CONTENT:')[1].strip())
            elif 'HARDNESS_INDEX:' in line:
                adjustments['hardness_index'] = float(line.split('HARDNESS_INDEX:')[1].strip())
            elif 'REASON:' in line:
                adjustments['reason'] = line.split('REASON:')[1].strip()
        
        # Clamp all values to valid ranges
        adjustments['feed_rate'] = max(35, min(70, adjustments['feed_rate']))
        adjustments['mill_load'] = max(60, min(95, adjustments['mill_load']))
        adjustments['limestone_purity'] = max(80, min(95, adjustments['limestone_purity']))
        adjustments['moisture_content'] = max(1, min(8, adjustments['moisture_content']))
        adjustments['hardness_index'] = max(6, min(18, adjustments['hardness_index']))
        
        return adjustments
        
    except Exception as e:
        st.error(f"Raw Materials AI Error: {e}")
        return {
            'feed_rate': feed_rate,
            'mill_load': mill_load,
            'limestone_purity': limestone_purity,
            'moisture_content': moisture_content,
            'hardness_index': hardness_index,
            'reason': f"Error: {str(e)}"
        }
    
def get_clinker_ai_adjustment(current_fuel, current_strength, current_co2, 
                              target_fuel, target_strength, target_co2,
                              kiln_temp, oxygen_level, feed_rate, alt_fuel_ratio,
                              lsf, sm, am, model_name):
    """Use Gemini to determine clinker process adjustments for ALL parameters"""
    try:
        genai.configure(api_key=st.session_state.get('clinker_api_key', os.getenv('GEMINI_API_KEY')))
        model = genai.GenerativeModel(model_name)
        
        prompt = f"""You are an expert clinker production control engineer managing a cement plant kiln system.

Current System Status:
- Kiln Temperature: {kiln_temp:.0f}°C
- Oxygen Level: {oxygen_level:.1f}%
- Feed Rate: {feed_rate:.0f} t/hr
- Alternative Fuel Ratio: {alt_fuel_ratio:.0f}%
- LSF (Lime Saturation Factor): {lsf:.2f}
- Silica Modulus: {sm:.2f}
- Alumina Modulus: {am:.2f}

Current Performance:
- Fuel Consumption: {current_fuel:.0f} kcal/kg (Target: {target_fuel:.0f})
- 28-day Strength: {current_strength:.1f} MPa (Target: {target_strength:.1f})
- CO₂ Emissions: {current_co2:.0f} kg/t (Target: {target_co2:.0f})

Your task: Analyze the system and provide adjustments to ALL controllable parameters to optimize clinker production.

Controllable Parameters and Rules:
1. KILN_TEMPERATURE (1420-1480°C): Higher temp = better clinker quality but more fuel. Optimal: 1450°C. Max change: ±10°C per step
2. OXYGEN_LEVEL (2.0-6.0%): Lower = better combustion efficiency but risk instability. Optimal: 3-4%. Max change: ±0.5% per step
3. FEED_RATE (35-58 t/hr): Higher = more production but may affect quality. Max change: ±3 t/hr per step
4. ALT_FUEL_RATIO (5-40%): Higher = lower CO₂ and cost, but may affect stability. Max change: ±3% per step
5. LSF (0.88-1.02): Affects clinker reactivity. Optimal: 0.92-0.98. Max change: ±0.02 per step
6. SILICA_MODULUS (1.8-3.2): Affects strength development. Optimal: 2.2-2.6. Max change: ±0.1 per step
7. ALUMINA_MODULUS (1.0-2.0): Affects setting time and strength. Optimal: 1.2-1.6. Max change: ±0.1 per step

Optimization Goals:
- Minimize fuel consumption (< 720 kcal/kg)
- Achieve 28-day strength ≥ 55 MPa
- Minimize CO₂ emissions (< 850 kg/t)
- Maintain process stability
- Maximize alternative fuel usage (safely)

Key Relationships:
- Higher temp → higher strength but more fuel
- Higher alt fuel → lower CO₂ but needs careful oxygen control
- LSF affects free lime and clinker quality
- SM and AM affect cement properties and grindability

Respond ONLY in this exact format (no additional text):
KILN_TEMPERATURE: [number between 1420-1480]
OXYGEN_LEVEL: [number between 2.0-6.0]
FEED_RATE: [number between 35-58]
ALT_FUEL_RATIO: [number between 5-40]
LSF: [number between 0.88-1.02]
SILICA_MODULUS: [number between 1.8-3.2]
ALUMINA_MODULUS: [number between 1.0-2.0]
REASON: [brief one-line explanation of the optimization strategy]"""

        response = model.generate_content(prompt)
        text = response.text.strip()
        
        # Parse response with defaults
        adjustments = {
            'kiln_temp': kiln_temp,
            'oxygen_level': oxygen_level,
            'feed_rate': feed_rate,
            'alt_fuel_ratio': alt_fuel_ratio,
            'lsf': lsf,
            'sm': sm,
            'am': am,
            'reason': "AI adjustment"
        }
        
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if 'KILN_TEMPERATURE:' in line:
                adjustments['kiln_temp'] = float(line.split('KILN_TEMPERATURE:')[1].strip())
            elif 'OXYGEN_LEVEL:' in line:
                adjustments['oxygen_level'] = float(line.split('OXYGEN_LEVEL:')[1].strip())
            elif 'FEED_RATE:' in line:
                adjustments['feed_rate'] = float(line.split('FEED_RATE:')[1].strip())
            elif 'ALT_FUEL_RATIO:' in line:
                adjustments['alt_fuel_ratio'] = float(line.split('ALT_FUEL_RATIO:')[1].strip())
            elif 'LSF:' in line:
                adjustments['lsf'] = float(line.split('LSF:')[1].strip())
            elif 'SILICA_MODULUS:' in line:
                adjustments['sm'] = float(line.split('SILICA_MODULUS:')[1].strip())
            elif 'ALUMINA_MODULUS:' in line:
                adjustments['am'] = float(line.split('ALUMINA_MODULUS:')[1].strip())
            elif 'REASON:' in line:
                adjustments['reason'] = line.split('REASON:')[1].strip()
        
        # Clamp all values to valid ranges
        adjustments['kiln_temp'] = max(1420, min(1480, adjustments['kiln_temp']))
        adjustments['oxygen_level'] = max(2.0, min(6.0, adjustments['oxygen_level']))
        adjustments['feed_rate'] = max(35, min(58, adjustments['feed_rate']))
        adjustments['alt_fuel_ratio'] = max(5, min(40, adjustments['alt_fuel_ratio']))
        adjustments['lsf'] = max(0.88, min(1.02, adjustments['lsf']))
        adjustments['sm'] = max(1.8, min(3.2, adjustments['sm']))
        adjustments['am'] = max(1.0, min(2.0, adjustments['am']))
        
        return adjustments
        
    except Exception as e:
        st.error(f"Clinker AI Error: {e}")
        return {
            'kiln_temp': kiln_temp,
            'oxygen_level': oxygen_level,
            'feed_rate': feed_rate,
            'alt_fuel_ratio': alt_fuel_ratio,
            'lsf': lsf,
            'sm': sm,
            'am': am,
            'reason': f"Error: {str(e)}"
        }

def calculate_raw_materials_simulation(feed_rate, mill_load, limestone_purity, moisture_content, hardness_index):
    """Simulate Blaine fineness and energy based on controls"""
    # Base Blaine from feed and load interaction (higher feed/coarser, optimal load=finer)
    base_blaine = 4000 - (feed_rate * 20) + (mill_load * 10)
    
    # Material influences
    purity_factor = (limestone_purity - 88.5) * 5
    moisture_factor = moisture_content * (-15)
    hardness_factor = hardness_index * 10
    
    # Add noise
    noise = np.random.uniform(-50, 50)
    
    # Final Blaine
    blaine = base_blaine + purity_factor + moisture_factor + hardness_factor + noise
    blaine = max(2800, min(4500, blaine))
    
    # Energy simulation
    base_energy = (feed_rate / 50) * 60 + (100 - mill_load) * 0.5
    energy = base_energy + hardness_factor * 0.5 + moisture_factor * 0.2 + np.random.uniform(-2, 2)
    energy = max(60, min(100, energy))
    
    return blaine, energy

def create_dashboard_overview():
    """Create main dashboard overview"""
    st.markdown('<div class="main-header">🏭 Cement Plant AI Optimization Platform</div>', unsafe_allow_html=True)
    
    # Key Performance Indicators
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="🔥 Energy Efficiency",
            value="92 kWh/t",
            delta="-8 kWh/t",
            help="Raw meal grinding energy consumption"
        )
    
    with col2:
        st.metric(
            label="🌱 Alt Fuel Ratio",
            value="35%",
            delta="+5%",
            help="Alternative fuel substitution rate"
        )
    
    with col3:
        st.metric(
            label="💪 Cement Strength",
            value="58 MPa",
            delta="+3 MPa",
            help="28-day compressive strength"
        )
    
    with col4:
        st.metric(
            label="🌍 CO₂ Reduction",
            value="820 kg/t",
            delta="-30 kg/t",
            help="CO₂ emissions per ton clinker"
        )
    
    with col5:
        st.metric(
            label="⚡ Power Factor",
            value="0.92",
            delta="+0.04",
            help="Plant power factor"
        )

import asyncio
import websockets
import json
from email_notification_module import PlantEmailNotifier, send_websocket_notification

# Initialize the email notifier in session state
if 'email_notifier' not in st.session_state:
    st.session_state.email_notifier = PlantEmailNotifier()
    # Start WebSocket server in background
    st.session_state.email_notifier.start_server_thread()

# Add email configuration to sidebar
def add_email_config_to_sidebar():
    """Add email configuration section to sidebar"""
    st.sidebar.markdown("---")
    st.sidebar.header("📧 Email Notifications")
    
    with st.sidebar.expander("⚙️ Configure Email Settings"):
        smtp_server = st.text_input("SMTP Server", value="smtp.gmail.com", key="smtp_server")
        smtp_port = st.number_input("SMTP Port", value=587, key="smtp_port")
        sender_email = st.text_input("Sender Email", key="sender_email")
        sender_password = st.text_input("Sender Password", type="password", key="sender_password")
        admin_email = st.text_input("Admin Email", key="admin_email")
        
        if st.button("💾 Save Email Config", key="save_email_config"):
            if all([smtp_server, sender_email, sender_password, admin_email]):
                st.session_state.email_notifier.smtp_server = smtp_server
                st.session_state.email_notifier.smtp_port = smtp_port
                st.session_state.email_notifier.sender_email = sender_email
                st.session_state.email_notifier.sender_password = sender_password
                st.session_state.email_notifier.admin_email = admin_email
                st.success("✅ Email configuration saved!")
            else:
                st.error("❌ Please fill all fields")
    
    # Enable/disable email notifications
    email_notifications_enabled = st.sidebar.checkbox(
        "📧 Enable Email Notifications",
        value=st.session_state.get('email_notifications_enabled', False),
        key="email_toggle"
    )
    st.session_state.email_notifications_enabled = email_notifications_enabled
    
    if email_notifications_enabled:
        st.sidebar.info("✅ Email alerts are active")
    else:
        st.sidebar.info("⭕ Email alerts are disabled")


# Modified function to send notification when sliders are adjusted
def send_raw_materials_notification():
    """Send email notification with current raw materials data"""
    if not st.session_state.get('email_notifications_enabled', False):
        return
    
    if not st.session_state.email_notifier.admin_email:
        st.warning("⚠️ Admin email not configured. Please configure in sidebar.")
        return
    
    # Prepare plant data
    plant_data = {
        'current_blaine': st.session_state.get('raw_materials_current_blaine', 0),
        'target_blaine': st.session_state.raw_materials_target_blaine,
        'tolerance': st.session_state.raw_materials_tolerance,
        'feed_rate': st.session_state.feed_rate,
        'mill_load': st.session_state.mill_load,
        'limestone_purity': st.session_state.limestone_purity,
        'moisture_content': st.session_state.moisture_content,
        'hardness_index': st.session_state.hardness_index,
        'energy': st.session_state.get('raw_materials_current_energy', 0),
        'ai_enabled': st.session_state.raw_materials_ai_enabled,
        'last_adjustment': st.session_state.raw_materials_last_adjustment
    }
    
    # Send via WebSocket
    try:
        with st.spinner("📧 Sending notification..."):
            result = send_websocket_notification(plant_data)
            
            if result.get('status') == 'success':
                st.success(f"✅ Email notification sent to {st.session_state.email_notifier.admin_email}")
            else:
                st.error(f"❌ Failed to send notification: {result.get('message')}")
    except Exception as e:
        st.error(f"❌ Notification error: {e}")


def render_raw_materials_tab():
    """Render raw materials and grinding optimization tab with email notifications"""
    st.header("🔨 Raw Materials & Grinding Optimization")
    
    # Sidebar for AI configuration
    with st.sidebar:
        st.header("🤖 Raw Materials AI Agent")
        api_key_input = st.text_input("Gemini API Key", type="password", 
                                      value=st.session_state.raw_materials_api_key,
                                      help="Enter your Google Gemini API key")
        if api_key_input:
            st.session_state.raw_materials_api_key = api_key_input
            try:
                genai.configure(api_key=api_key_input)
                st.success("✅ API Key configured")
            except Exception as e:
                st.error(f"❌ Error: {e}")
        
        model_name = st.selectbox(
            "Select Model",
            ["gemini-pro", "gemini-2.5-flash", "gemini-1.5-pro"],
            index=1
        )
        
        st.markdown("---")
        st.header("🎯 Targets")
        target_blaine = st.slider("Target Blaine Fineness (cm²/g)", 3000, 4200, 
                                  st.session_state.raw_materials_target_blaine, 50)
        st.session_state.raw_materials_target_blaine = target_blaine
        tolerance = st.slider("Tolerance (± cm²/g)", 50, 200, 
                             st.session_state.raw_materials_tolerance, 10)
        st.session_state.raw_materials_tolerance = tolerance
        
        st.markdown("---")
        ai_enabled = st.toggle("Enable AI Agent", value=st.session_state.raw_materials_ai_enabled)
        st.session_state.raw_materials_ai_enabled = ai_enabled
        
        if ai_enabled:
            st.info("🤖 AI will adjust ALL parameters automatically")
        else:
            st.info("👤 Manual control mode - adjust sliders freely")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📊 Process Parameters")
        
        # Initialize session state for ALL parameters if not present
        # Ensure all values are floats to match slider types
        if 'feed_rate' not in st.session_state:
            st.session_state.feed_rate = 52.0
        else:
            st.session_state.feed_rate = float(st.session_state.feed_rate)
            
        if 'mill_load' not in st.session_state:
            st.session_state.mill_load = 78.0
        else:
            st.session_state.mill_load = float(st.session_state.mill_load)
            
        if 'limestone_purity' not in st.session_state:
            st.session_state.limestone_purity = 88.5
        else:
            st.session_state.limestone_purity = float(st.session_state.limestone_purity)
            
        if 'moisture_content' not in st.session_state:
            st.session_state.moisture_content = 4.2
        else:
            st.session_state.moisture_content = float(st.session_state.moisture_content)
            
        if 'hardness_index' not in st.session_state:
            st.session_state.hardness_index = 10.5
        else:
            st.session_state.hardness_index = float(st.session_state.hardness_index)
        
        # Display all parameters with AI control
        st.caption("🤖 AI controls all parameters when enabled" if st.session_state.raw_materials_ai_enabled 
                  else "👤 Manually control all parameters")
        
        # Material Properties Section
        st.markdown("**🪨 Material Properties**")
        
        if not st.session_state.raw_materials_ai_enabled:
            limestone_purity = st.slider("Limestone Purity (%)", 80.0, 95.0, 
                                        float(st.session_state.limestone_purity), 0.1)
            st.session_state.limestone_purity = float(limestone_purity)
            
            moisture_content = st.slider("Moisture Content (%)", 1.0, 8.0, 
                                        float(st.session_state.moisture_content), 0.1)
            st.session_state.moisture_content = float(moisture_content)
            
            hardness_index = st.slider("Material Hardness Index", 6.0, 18.0, 
                                      float(st.session_state.hardness_index), 0.1)
            st.session_state.hardness_index = float(hardness_index)
        else:
            # Read-only display when AI is enabled
            st.slider("Limestone Purity (%)", 80.0, 95.0, 
                     float(st.session_state.limestone_purity), 0.1, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Moisture Content (%)", 1.0, 8.0, 
                     float(st.session_state.moisture_content), 0.1, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Material Hardness Index", 6.0, 18.0, 
                     float(st.session_state.hardness_index), 0.1, disabled=True,
                     help="AI-controlled parameter")
        
        st.markdown("---")
        st.markdown("**⚙️ Mill Operation**")
        
        # Mill Operation Parameters
        if not st.session_state.raw_materials_ai_enabled:
            feed_rate = st.slider("Feed Rate (tons/hr)", 35.0, 70.0, 
                                 float(st.session_state.feed_rate), 0.5)
            st.session_state.feed_rate = float(feed_rate)
            
            mill_load = st.slider("Mill Load (%)", 60.0, 95.0, 
                                 float(st.session_state.mill_load), 1.0)
            st.session_state.mill_load = float(mill_load)
        else:
            st.slider("Feed Rate (tons/hr)", 35.0, 70.0, 
                     float(st.session_state.feed_rate), 0.5, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Mill Load (%)", 60.0, 95.0, 
                     float(st.session_state.mill_load), 1.0, disabled=True,
                     help="AI-controlled parameter")
        
        # Simulate current state
        current_blaine, current_energy = calculate_raw_materials_simulation(
            st.session_state.feed_rate, st.session_state.mill_load, 
            st.session_state.limestone_purity, st.session_state.moisture_content, 
            st.session_state.hardness_index
        )
        st.session_state.raw_materials_current_blaine = current_blaine
        st.session_state.raw_materials_current_energy = current_energy
        
        st.markdown("---")
        
        # AI Control buttons
        st.subheader("🤖 AI Controls")
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🔄 AI Adjust Now", 
                        disabled=not st.session_state.raw_materials_api_key or not st.session_state.raw_materials_ai_enabled,
                        use_container_width=True,
                        help="AI will analyze and adjust ALL parameters"):
                with st.spinner("🤖 AI analyzing and optimizing all parameters..."):
                    adjustments = get_raw_materials_ai_adjustment(
                        st.session_state.raw_materials_current_blaine,
                        st.session_state.raw_materials_target_blaine,
                        st.session_state.feed_rate,
                        st.session_state.mill_load,
                        st.session_state.limestone_purity,
                        st.session_state.moisture_content,
                        st.session_state.hardness_index,
                        st.session_state.raw_materials_current_energy,
                        model_name
                    )
                    send_raw_materials_notification()
                    # Apply ALL adjustments - ensure floats
                    st.session_state.feed_rate = float(adjustments['feed_rate'])
                    st.session_state.mill_load = float(adjustments['mill_load'])
                    st.session_state.limestone_purity = float(adjustments['limestone_purity'])
                    st.session_state.moisture_content = float(adjustments['moisture_content'])
                    st.session_state.hardness_index = float(adjustments['hardness_index'])
                    st.session_state.raw_materials_last_adjustment = adjustments['reason']
                    
                    # Update simulation
                    new_blaine, new_energy = calculate_raw_materials_simulation(
                        adjustments['feed_rate'], adjustments['mill_load'],
                        adjustments['limestone_purity'], adjustments['moisture_content'],
                        adjustments['hardness_index']
                    )
                    st.session_state.raw_materials_current_blaine = new_blaine
                    st.session_state.raw_materials_current_energy = new_energy
                    
                    st.success(f"✅ All parameters adjusted by AI")
                    st.rerun()
        
        with col_btn2:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.raw_materials_history = []
                st.rerun()
        
        # Auto-optimize
        auto_run = st.checkbox("🤖 Auto-Optimize (continuous)", value=False, 
                               disabled=not st.session_state.raw_materials_ai_enabled,
                               help="AI will continuously adjust ALL parameters to maintain target")
        
        if auto_run:
            adjust_interval = st.slider("Adjustment Interval (seconds)", 2, 15, 5)
            st.caption(f"⏱️ AI adjusts every {adjust_interval}s")
        
        # Auto-run logic
        if 'raw_materials_last_run_time' not in st.session_state:
            st.session_state.raw_materials_last_run_time = 0
        
        should_auto_run = False
        if auto_run and st.session_state.raw_materials_ai_enabled and st.session_state.raw_materials_api_key:
            import time
            current_time = time.time()
            if current_time - st.session_state.raw_materials_last_run_time >= adjust_interval:
                should_auto_run = True
                st.session_state.raw_materials_last_run_time = current_time
        
        if st.button("▶️ Run Simulation Step", use_container_width=True) or should_auto_run:
            # Get AI adjustment if enabled
            if st.session_state.raw_materials_ai_enabled and st.session_state.raw_materials_api_key:
                with st.spinner("🤖 AI optimizing all parameters..."):
                    adjustments = get_raw_materials_ai_adjustment(
                        st.session_state.raw_materials_current_blaine,
                        st.session_state.raw_materials_target_blaine,
                        st.session_state.feed_rate,
                        st.session_state.mill_load,
                        st.session_state.limestone_purity,
                        st.session_state.moisture_content,
                        st.session_state.hardness_index,
                        st.session_state.raw_materials_current_energy,
                        model_name
                    )
                    
                    # Apply ALL adjustments - ensure floats
                    st.session_state.feed_rate = float(adjustments['feed_rate'])
                    st.session_state.mill_load = float(adjustments['mill_load'])
                    st.session_state.limestone_purity = float(adjustments['limestone_purity'])
                    st.session_state.moisture_content = float(adjustments['moisture_content'])
                    st.session_state.hardness_index = float(adjustments['hardness_index'])
                    st.session_state.raw_materials_last_adjustment = adjustments['reason']
            
            # Update simulation
            new_blaine, new_energy = calculate_raw_materials_simulation(
                st.session_state.feed_rate, st.session_state.mill_load,
                st.session_state.limestone_purity, st.session_state.moisture_content,
                st.session_state.hardness_index
            )
            st.session_state.raw_materials_current_blaine = new_blaine
            st.session_state.raw_materials_current_energy = new_energy
            
            # Add to history
            st.session_state.raw_materials_history.append({
                'time': datetime.now().strftime('%H:%M:%S'),
                'blaine': new_blaine,
                'target_blaine': st.session_state.raw_materials_target_blaine,
                'feed_rate': st.session_state.feed_rate,
                'mill_load': st.session_state.mill_load,
                'limestone_purity': st.session_state.limestone_purity,
                'moisture_content': st.session_state.moisture_content,
                'hardness_index': st.session_state.hardness_index,
                'energy': new_energy
            })
            
            # Keep last 50 points
            if len(st.session_state.raw_materials_history) > 50:
                st.session_state.raw_materials_history = st.session_state.raw_materials_history[-50:]
            
            if should_auto_run:
                import time
                time.sleep(0.5)
            
            st.rerun()
    
    with col2:
        st.subheader("📈 Analysis Results")
        
        # Current metrics - Top Row
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            delta_blaine = st.session_state.raw_materials_current_blaine - st.session_state.raw_materials_target_blaine
            st.metric("Current Blaine Fineness", f"{st.session_state.raw_materials_current_blaine:.0f} cm²/g", 
                     f"{delta_blaine:+.0f} vs target")
        
        with metric_col2:
            st.metric("Target Blaine Fineness", f"{st.session_state.raw_materials_target_blaine:.0f} cm²/g")
        
        with metric_col3:
            in_range = abs(delta_blaine) <= st.session_state.raw_materials_tolerance
            status = "✅ In Range" if in_range else "⚠️ Out of Range"
            st.metric("Status", status)
        
        # Parameter display - organized by category
        st.markdown("**⚙️ Current Operating Parameters**")
        
        param_col1, param_col2 = st.columns(2)
        
        with param_col1:
            st.metric("Feed Rate", f"{st.session_state.feed_rate:.1f} t/hr", 
                     help="Raw material feed rate to mill")
            st.metric("Mill Load", f"{st.session_state.mill_load:.1f}%",
                     help="Mill filling percentage")
            st.metric("Energy Consumption", f"{st.session_state.raw_materials_current_energy:.1f} kWh/t",
                     help="Specific energy consumption")
        
        with param_col2:
            st.metric("Limestone Purity", f"{st.session_state.limestone_purity:.1f}%",
                     help="CaCO3 content in limestone")
            st.metric("Moisture Content", f"{st.session_state.moisture_content:.1f}%",
                     help="Material moisture level")
            st.metric("Hardness Index", f"{st.session_state.hardness_index:.1f}",
                     help="Material grinding difficulty")
        
        # AI adjustment display
        if st.session_state.raw_materials_ai_enabled and st.session_state.raw_materials_last_adjustment:
            st.markdown("---")
            st.subheader("🤖 Latest AI Strategy")
            st.info(st.session_state.raw_materials_last_adjustment)
            
            # Show parameter changes
            with st.expander("📊 View Parameter Details", expanded=False):
                detail_col1, detail_col2 = st.columns(2)
                
                with detail_col1:
                    st.write("**Mill Operation:**")
                    st.write(f"• Feed Rate: {st.session_state.feed_rate:.1f} t/hr")
                    st.write(f"• Mill Load: {st.session_state.mill_load:.1f}%")
                
                with detail_col2:
                    st.write("**Material Properties:**")
                    st.write(f"• Purity: {st.session_state.limestone_purity:.1f}%")
                    st.write(f"• Moisture: {st.session_state.moisture_content:.1f}%")
                    st.write(f"• Hardness: {st.session_state.hardness_index:.1f}")

        st.markdown("---")
        st.subheader("📧 Notifications")
        
        if st.button("📧 Send Status Email Now", 
                    use_container_width=True,
                    help="Manually trigger email notification with current parameters"):
            send_raw_materials_notification()
        
        # Auto-email option
        auto_email = st.checkbox(
            "📧 Auto-email on parameter change",
            value=st.session_state.get('auto_email_enabled', False),
            help="Automatically send email when any parameter is adjusted"
        )
        st.session_state.auto_email_enabled = auto_email
        
        if auto_email and st.session_state.get('email_notifications_enabled', False):
            st.caption("✅ Will send email on next parameter change")
        
        # History chart
        st.markdown("---")
        st.subheader("📉 Process Trend")
        
        if st.session_state.raw_materials_history:
            df = pd.DataFrame(st.session_state.raw_materials_history)
            
            # Create multi-line chart
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df['time'], y=df['blaine'],
                mode='lines+markers',
                name='Actual Blaine',
                line=dict(color='blue', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=df['time'], y=df['target_blaine'],
                mode='lines',
                name='Target Blaine',
                line=dict(color='green', width=2, dash='dash')
            ))
            
            fig.update_layout(
                title="Blaine Fineness Trend",
                xaxis_title="Time",
                yaxis_title="Blaine (cm²/g)",
                height=300,
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Energy trend
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=df['time'], y=df['energy'],
                mode='lines+markers',
                name='Energy Consumption',
                line=dict(color='red', width=2),
                fill='tozeroy'
            ))
            
            fig2.update_layout(
                title="Energy Consumption Trend",
                xaxis_title="Time",
                yaxis_title="Energy (kWh/t)",
                height=250,
                showlegend=False
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("👆 Run simulation to see trends and analysis")

def get_clinker_ai_adjustment(current_fuel, current_strength, current_co2, 
                              target_fuel, target_strength, target_co2,
                              kiln_temp, oxygen_level, feed_rate, alt_fuel_ratio,
                              lsf, sm, am, model_name):
    """Use Gemini to determine clinker process adjustments for ALL parameters"""
    try:
        genai.configure(api_key=st.session_state.get('clinker_api_key', os.getenv('GEMINI_API_KEY')))
        model = genai.GenerativeModel(model_name)
        
        prompt = f"""You are an expert clinker production control engineer managing a cement plant kiln system.

Current System Status:
- Kiln Temperature: {kiln_temp:.0f}°C
- Oxygen Level: {oxygen_level:.1f}%
- Feed Rate: {feed_rate:.0f} t/hr
- Alternative Fuel Ratio: {alt_fuel_ratio:.0f}%
- LSF (Lime Saturation Factor): {lsf:.2f}
- Silica Modulus: {sm:.2f}
- Alumina Modulus: {am:.2f}

Current Performance:
- Fuel Consumption: {current_fuel:.0f} kcal/kg (Target: {target_fuel:.0f})
- 28-day Strength: {current_strength:.1f} MPa (Target: {target_strength:.1f})
- CO₂ Emissions: {current_co2:.0f} kg/t (Target: {target_co2:.0f})

Your task: Analyze the system and provide adjustments to ALL controllable parameters to optimize clinker production.

Controllable Parameters and Rules:
1. KILN_TEMPERATURE (1420-1480°C): Higher temp = better clinker quality but more fuel. Optimal: 1450°C. Max change: ±10°C per step
2. OXYGEN_LEVEL (2.0-6.0%): Lower = better combustion efficiency but risk instability. Optimal: 3-4%. Max change: ±0.5% per step
3. FEED_RATE (35-58 t/hr): Higher = more production but may affect quality. Max change: ±3 t/hr per step
4. ALT_FUEL_RATIO (5-40%): Higher = lower CO₂ and cost, but may affect stability. Max change: ±3% per step
5. LSF (0.88-1.02): Affects clinker reactivity. Optimal: 0.92-0.98. Max change: ±0.02 per step
6. SILICA_MODULUS (1.8-3.2): Affects strength development. Optimal: 2.2-2.6. Max change: ±0.1 per step
7. ALUMINA_MODULUS (1.0-2.0): Affects setting time and strength. Optimal: 1.2-1.6. Max change: ±0.1 per step

Optimization Goals:
- Minimize fuel consumption (< 720 kcal/kg)
- Achieve 28-day strength ≥ 55 MPa
- Minimize CO₂ emissions (< 850 kg/t)
- Maintain process stability
- Maximize alternative fuel usage (safely)

Key Relationships:
- Higher temp → higher strength but more fuel
- Higher alt fuel → lower CO₂ but needs careful oxygen control
- LSF affects free lime and clinker quality
- SM and AM affect cement properties and grindability

Respond ONLY in this exact format (no additional text):
KILN_TEMPERATURE: [number between 1420-1480]
OXYGEN_LEVEL: [number between 2.0-6.0]
FEED_RATE: [number between 35-58]
ALT_FUEL_RATIO: [number between 5-40]
LSF: [number between 0.88-1.02]
SILICA_MODULUS: [number between 1.8-3.2]
ALUMINA_MODULUS: [number between 1.0-2.0]
REASON: [brief one-line explanation of the optimization strategy]"""

        response = model.generate_content(prompt)
        text = response.text.strip()
        
        # Parse response with defaults
        adjustments = {
            'kiln_temp': kiln_temp,
            'oxygen_level': oxygen_level,
            'feed_rate': feed_rate,
            'alt_fuel_ratio': alt_fuel_ratio,
            'lsf': lsf,
            'sm': sm,
            'am': am,
            'reason': "AI adjustment"
        }
        
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if 'KILN_TEMPERATURE:' in line:
                adjustments['kiln_temp'] = float(line.split('KILN_TEMPERATURE:')[1].strip())
            elif 'OXYGEN_LEVEL:' in line:
                adjustments['oxygen_level'] = float(line.split('OXYGEN_LEVEL:')[1].strip())
            elif 'FEED_RATE:' in line:
                adjustments['feed_rate'] = float(line.split('FEED_RATE:')[1].strip())
            elif 'ALT_FUEL_RATIO:' in line:
                adjustments['alt_fuel_ratio'] = float(line.split('ALT_FUEL_RATIO:')[1].strip())
            elif 'LSF:' in line:
                adjustments['lsf'] = float(line.split('LSF:')[1].strip())
            elif 'SILICA_MODULUS:' in line:
                adjustments['sm'] = float(line.split('SILICA_MODULUS:')[1].strip())
            elif 'ALUMINA_MODULUS:' in line:
                adjustments['am'] = float(line.split('ALUMINA_MODULUS:')[1].strip())
            elif 'REASON:' in line:
                adjustments['reason'] = line.split('REASON:')[1].strip()
        
        # Clamp all values to valid ranges
        adjustments['kiln_temp'] = max(1420, min(1480, adjustments['kiln_temp']))
        adjustments['oxygen_level'] = max(2.0, min(6.0, adjustments['oxygen_level']))
        adjustments['feed_rate'] = max(35, min(58, adjustments['feed_rate']))
        adjustments['alt_fuel_ratio'] = max(5, min(40, adjustments['alt_fuel_ratio']))
        adjustments['lsf'] = max(0.88, min(1.02, adjustments['lsf']))
        adjustments['sm'] = max(1.8, min(3.2, adjustments['sm']))
        adjustments['am'] = max(1.0, min(2.0, adjustments['am']))
        
        return adjustments
        
    except Exception as e:
        st.error(f"Clinker AI Error: {e}")
        return {
            'kiln_temp': kiln_temp,
            'oxygen_level': oxygen_level,
            'feed_rate': feed_rate,
            'alt_fuel_ratio': alt_fuel_ratio,
            'lsf': lsf,
            'sm': sm,
            'am': am,
            'reason': f"Error: {str(e)}"
        }

def render_clinker_tab():
    """Render clinker optimization tab with full AI control"""
    st.header("🔥 Clinker Production Optimization")
    
    # Initialize session state for clinker AI
    if 'clinker_ai_enabled' not in st.session_state:
        st.session_state.clinker_ai_enabled = False
    if 'clinker_history' not in st.session_state:
        st.session_state.clinker_history = []
    if 'clinker_last_adjustment' not in st.session_state:
        st.session_state.clinker_last_adjustment = ""
    if 'clinker_api_key' not in st.session_state:
        st.session_state.clinker_api_key = os.getenv('GEMINI_API_KEY')
    
    # Sidebar for AI configuration
    with st.sidebar:
        st.markdown("---")
        st.header("🤖 Clinker AI Agent")
        
        api_key_input = st.text_input("Clinker API Key", type="password", 
                                      value=st.session_state.clinker_api_key,
                                      help="Gemini API key for clinker optimization",
                                      key="clinker_api_input")
        if api_key_input:
            st.session_state.clinker_api_key = api_key_input
            try:
                genai.configure(api_key=api_key_input)
                st.success("✅ Clinker API configured")
            except Exception as e:
                st.error(f"❌ Error: {e}")
        
        clinker_model = st.selectbox(
            "Clinker Model",
            ["gemini-pro", "gemini-2.5-flash", "gemini-1.5-pro"],
            index=1,
            key="clinker_model_select"
        )
        
        st.markdown("---")
        st.header("🎯 Clinker Targets")
        
        target_fuel = st.number_input("Target Fuel (kcal/kg)", 650, 800, 720, 10, key="target_fuel")
        target_strength = st.number_input("Target Strength (MPa)", 50.0, 65.0, 55.0, 1.0, key="target_strength")
        target_co2 = st.number_input("Target CO₂ (kg/t)", 750, 900, 850, 10, key="target_co2")
        
        st.markdown("---")
        clinker_ai_enabled = st.toggle("Enable Clinker AI Agent", 
                                       value=st.session_state.clinker_ai_enabled,
                                       key="clinker_ai_toggle")
        st.session_state.clinker_ai_enabled = clinker_ai_enabled
        
        if clinker_ai_enabled:
            st.info("🤖 AI will optimize ALL clinker parameters")
        else:
            st.info("👤 Manual control mode")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🌡️ Kiln Parameters")
        
        # Initialize all session state parameters with float values
        if 'clinker_kiln_temp' not in st.session_state:
            st.session_state.clinker_kiln_temp = 1450.0
        else:
            st.session_state.clinker_kiln_temp = float(st.session_state.clinker_kiln_temp)
            
        if 'clinker_oxygen_level' not in st.session_state:
            st.session_state.clinker_oxygen_level = 3.5
        else:
            st.session_state.clinker_oxygen_level = float(st.session_state.clinker_oxygen_level)
            
        if 'clinker_feed_rate' not in st.session_state:
            st.session_state.clinker_feed_rate = 45.0
        else:
            st.session_state.clinker_feed_rate = float(st.session_state.clinker_feed_rate)
            
        if 'clinker_alt_fuel_ratio' not in st.session_state:
            st.session_state.clinker_alt_fuel_ratio = 22.0
        else:
            st.session_state.clinker_alt_fuel_ratio = float(st.session_state.clinker_alt_fuel_ratio)
            
        if 'clinker_lsf' not in st.session_state:
            st.session_state.clinker_lsf = 0.95
        else:
            st.session_state.clinker_lsf = float(st.session_state.clinker_lsf)
            
        if 'clinker_sm' not in st.session_state:
            st.session_state.clinker_sm = 2.4
        else:
            st.session_state.clinker_sm = float(st.session_state.clinker_sm)
            
        if 'clinker_am' not in st.session_state:
            st.session_state.clinker_am = 1.4
        else:
            st.session_state.clinker_am = float(st.session_state.clinker_am)
        
        st.caption("🤖 AI controls all parameters when enabled" if st.session_state.clinker_ai_enabled 
                  else "👤 Manually control all parameters")
        st.markdown("---")
        ai_enabled = st.toggle("Enable AI Agent", value=st.session_state.raw_materials_ai_enabled)
        st.session_state.raw_materials_ai_enabled = ai_enabled
        # Process Parameters Section
        st.markdown("**🔥 Process Control**")
        
        if not st.session_state.clinker_ai_enabled:
            kiln_temp = st.slider("Kiln Temperature (°C)", 1420.0, 1480.0, 
                                 float(st.session_state.clinker_kiln_temp), 5.0)
            st.session_state.clinker_kiln_temp = float(kiln_temp)
            
            oxygen_level = st.slider("Oxygen Level (%)", 2.0, 6.0, 
                                    float(st.session_state.clinker_oxygen_level), 0.1)
            st.session_state.clinker_oxygen_level = float(oxygen_level)
            
            feed_rate = st.slider("Feed Rate (t/hr)", 35.0, 58.0, 
                                 float(st.session_state.clinker_feed_rate), 1.0)
            st.session_state.clinker_feed_rate = float(feed_rate)
            
            alt_fuel_ratio = st.slider("Alternative Fuel Ratio (%)", 5.0, 40.0, 
                                      float(st.session_state.clinker_alt_fuel_ratio), 1.0)
            st.session_state.clinker_alt_fuel_ratio = float(alt_fuel_ratio)
        else:
            st.slider("Kiln Temperature (°C)", 1420.0, 1480.0, 
                     float(st.session_state.clinker_kiln_temp), 5.0, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Oxygen Level (%)", 2.0, 6.0, 
                     float(st.session_state.clinker_oxygen_level), 0.1, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Feed Rate (t/hr)", 35.0, 58.0, 
                     float(st.session_state.clinker_feed_rate), 1.0, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Alternative Fuel Ratio (%)", 5.0, 40.0, 
                     float(st.session_state.clinker_alt_fuel_ratio), 1.0, disabled=True,
                     help="AI-controlled parameter")
        
        st.markdown("---")
        st.markdown("**🧪 Raw Meal Chemistry**")
        
        if not st.session_state.clinker_ai_enabled:
            lsf = st.slider("LSF (Lime Saturation Factor)", 0.88, 1.02, 
                           float(st.session_state.clinker_lsf), 0.01)
            st.session_state.clinker_lsf = float(lsf)
            
            sm = st.slider("Silica Modulus", 1.8, 3.2, 
                          float(st.session_state.clinker_sm), 0.1)
            st.session_state.clinker_sm = float(sm)
            
            am = st.slider("Alumina Modulus", 1.0, 2.0, 
                          float(st.session_state.clinker_am), 0.1)
            st.session_state.clinker_am = float(am)
        else:
            st.slider("LSF (Lime Saturation Factor)", 0.88, 1.02, 
                     float(st.session_state.clinker_lsf), 0.01, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Silica Modulus", 1.8, 3.2, 
                     float(st.session_state.clinker_sm), 0.1, disabled=True,
                     help="AI-controlled parameter")
            st.slider("Alumina Modulus", 1.0, 2.0, 
                     float(st.session_state.clinker_am), 0.1, disabled=True,
                     help="AI-controlled parameter")
        
        # Simulate current state
        current_fuel, current_strength, current_co2 = calculate_clinker_simulation(
            st.session_state.clinker_kiln_temp,
            st.session_state.clinker_oxygen_level,
            st.session_state.clinker_feed_rate,
            st.session_state.clinker_alt_fuel_ratio,
            st.session_state.clinker_lsf,
            st.session_state.clinker_sm,
            st.session_state.clinker_am
        )
        
        st.session_state.clinker_current_fuel = current_fuel
        st.session_state.clinker_current_strength = current_strength
        st.session_state.clinker_current_co2 = current_co2
        
        st.markdown("---")
        
        # AI Control buttons
        st.subheader("🤖 AI Controls")
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🔄 AI Optimize Now", 
                        disabled=not st.session_state.clinker_api_key or not st.session_state.clinker_ai_enabled,
                        use_container_width=True,
                        help="AI will analyze and optimize ALL clinker parameters"):
                with st.spinner("🤖 AI optimizing clinker production..."):
                    adjustments = get_clinker_ai_adjustment(
                        current_fuel, current_strength, current_co2,
                        target_fuel, target_strength, target_co2,
                        st.session_state.clinker_kiln_temp,
                        st.session_state.clinker_oxygen_level,
                        st.session_state.clinker_feed_rate,
                        st.session_state.clinker_alt_fuel_ratio,
                        st.session_state.clinker_lsf,
                        st.session_state.clinker_sm,
                        st.session_state.clinker_am,
                        clinker_model
                    )
                    
                    # Apply ALL adjustments
                    st.session_state.clinker_kiln_temp = float(adjustments['kiln_temp'])
                    st.session_state.clinker_oxygen_level = float(adjustments['oxygen_level'])
                    st.session_state.clinker_feed_rate = float(adjustments['feed_rate'])
                    st.session_state.clinker_alt_fuel_ratio = float(adjustments['alt_fuel_ratio'])
                    st.session_state.clinker_lsf = float(adjustments['lsf'])
                    st.session_state.clinker_sm = float(adjustments['sm'])
                    st.session_state.clinker_am = float(adjustments['am'])
                    st.session_state.clinker_last_adjustment = adjustments['reason']
                    
                    # Update simulation
                    new_fuel, new_strength, new_co2 = calculate_clinker_simulation(
                        adjustments['kiln_temp'], adjustments['oxygen_level'],
                        adjustments['feed_rate'], adjustments['alt_fuel_ratio'],
                        adjustments['lsf'], adjustments['sm'], adjustments['am']
                    )
                    st.session_state.clinker_current_fuel = new_fuel
                    st.session_state.clinker_current_strength = new_strength
                    st.session_state.clinker_current_co2 = new_co2
                    
                    st.success(f"✅ All clinker parameters optimized by AI")
                    st.rerun()
        
        with col_btn2:
            if st.button("🗑️ Clear History", use_container_width=True, key="clinker_clear"):
                st.session_state.clinker_history = []
                st.rerun()
        
        # Auto-optimize
        auto_run_clinker = st.checkbox("🤖 Auto-Optimize (continuous)", value=False, 
                                       disabled=not st.session_state.clinker_ai_enabled,
                                       help="AI will continuously optimize clinker parameters",
                                       key="clinker_auto_run")
        
        if auto_run_clinker:
            clinker_interval = st.slider("Adjustment Interval (seconds)", 3, 20, 8, key="clinker_interval")
            st.caption(f"⏱️ AI adjusts every {clinker_interval}s")
        
        # Auto-run logic
        if 'clinker_last_run_time' not in st.session_state:
            st.session_state.clinker_last_run_time = 0
        
        should_auto_run = False
        if auto_run_clinker and st.session_state.clinker_ai_enabled and st.session_state.clinker_api_key:
            import time
            current_time = time.time()
            if current_time - st.session_state.clinker_last_run_time >= clinker_interval:
                should_auto_run = True
                st.session_state.clinker_last_run_time = current_time
        
        if st.button("▶️ Run Simulation Step", use_container_width=True, key="clinker_sim_step") or should_auto_run:
            # Get AI adjustment if enabled
            if st.session_state.clinker_ai_enabled and st.session_state.clinker_api_key:
                with st.spinner("🤖 AI optimizing clinker..."):
                    adjustments = get_clinker_ai_adjustment(
                        current_fuel, current_strength, current_co2,
                        target_fuel, target_strength, target_co2,
                        st.session_state.clinker_kiln_temp,
                        st.session_state.clinker_oxygen_level,
                        st.session_state.clinker_feed_rate,
                        st.session_state.clinker_alt_fuel_ratio,
                        st.session_state.clinker_lsf,
                        st.session_state.clinker_sm,
                        st.session_state.clinker_am,
                        clinker_model
                    )
                    
                    # Apply ALL adjustments
                    st.session_state.clinker_kiln_temp = float(adjustments['kiln_temp'])
                    st.session_state.clinker_oxygen_level = float(adjustments['oxygen_level'])
                    st.session_state.clinker_feed_rate = float(adjustments['feed_rate'])
                    st.session_state.clinker_alt_fuel_ratio = float(adjustments['alt_fuel_ratio'])
                    st.session_state.clinker_lsf = float(adjustments['lsf'])
                    st.session_state.clinker_sm = float(adjustments['sm'])
                    st.session_state.clinker_am = float(adjustments['am'])
                    st.session_state.clinker_last_adjustment = adjustments['reason']
            
            # Update simulation
            new_fuel, new_strength, new_co2 = calculate_clinker_simulation(
                st.session_state.clinker_kiln_temp,
                st.session_state.clinker_oxygen_level,
                st.session_state.clinker_feed_rate,
                st.session_state.clinker_alt_fuel_ratio,
                st.session_state.clinker_lsf,
                st.session_state.clinker_sm,
                st.session_state.clinker_am
            )
            st.session_state.clinker_current_fuel = new_fuel
            st.session_state.clinker_current_strength = new_strength
            st.session_state.clinker_current_co2 = new_co2
            
            # Add to history
            st.session_state.clinker_history.append({
                'time': datetime.now().strftime('%H:%M:%S'),
                'fuel': new_fuel,
                'target_fuel': target_fuel,
                'strength': new_strength,
                'target_strength': target_strength,
                'co2': new_co2,
                'target_co2': target_co2,
                'kiln_temp': st.session_state.clinker_kiln_temp,
                'oxygen_level': st.session_state.clinker_oxygen_level,
                'feed_rate': st.session_state.clinker_feed_rate,
                'alt_fuel_ratio': st.session_state.clinker_alt_fuel_ratio,
                'lsf': st.session_state.clinker_lsf,
                'sm': st.session_state.clinker_sm,
                'am': st.session_state.clinker_am
            })
            
            # Keep last 50 points
            if len(st.session_state.clinker_history) > 50:
                st.session_state.clinker_history = st.session_state.clinker_history[-50:]
            
            if should_auto_run:
                import time
                time.sleep(0.5)
            
            st.rerun()
    
    with col2:
        st.subheader("📊 Clinker Performance")
        
        # Performance metrics - Top Row
        met_col1, met_col2, met_col3 = st.columns(3)
        
        with met_col1:
            fuel_delta = current_fuel - target_fuel
            fuel_color = "inverse" if fuel_delta > 0 else "normal"
            st.metric("⛽ Fuel Consumption", 
                     f"{current_fuel:.0f} kcal/kg",
                     f"{fuel_delta:+.0f} vs target",
                     delta_color=fuel_color)
        
        with met_col2:
            strength_delta = current_strength - target_strength
            strength_color = "normal" if strength_delta >= 0 else "inverse"
            st.metric("💪 28-day Strength", 
                     f"{current_strength:.1f} MPa",
                     f"{strength_delta:+.1f} vs target",
                     delta_color=strength_color)
        
        with met_col3:
            co2_delta = current_co2 - target_co2
            co2_color = "inverse" if co2_delta > 0 else "normal"
            st.metric("🌍 CO₂ Emissions", 
                     f"{current_co2:.0f} kg/t",
                     f"{co2_delta:+.0f} vs target",
                     delta_color=co2_color)
        
        # Process parameters display
        st.markdown("**⚙️ Current Process Parameters**")
        
        param_col1, param_col2 = st.columns(2)
        
        with param_col1:
            st.metric("Kiln Temperature", f"{st.session_state.clinker_kiln_temp:.0f}°C")
            st.metric("Oxygen Level", f"{st.session_state.clinker_oxygen_level:.1f}%")
            st.metric("Feed Rate", f"{st.session_state.clinker_feed_rate:.0f} t/hr")
            st.metric("Alt Fuel Ratio", f"{st.session_state.clinker_alt_fuel_ratio:.0f}%")
        
        with param_col2:
            st.metric("LSF", f"{st.session_state.clinker_lsf:.2f}")
            st.metric("Silica Modulus", f"{st.session_state.clinker_sm:.2f}")
            st.metric("Alumina Modulus", f"{st.session_state.clinker_am:.2f}")
        
        # AI adjustment display
        if st.session_state.clinker_ai_enabled and st.session_state.clinker_last_adjustment:
            st.markdown("---")
            st.subheader("🤖 Latest AI Strategy")
            st.info(st.session_state.clinker_last_adjustment)
            
            with st.expander("📊 View All Parameter Details", expanded=False):
                detail_col1, detail_col2 = st.columns(2)
                
                with detail_col1:
                    st.write("**Kiln Operation:**")
                    st.write(f"• Kiln Temp: {st.session_state.clinker_kiln_temp:.0f}°C")
                    st.write(f"• Oxygen Level: {st.session_state.clinker_oxygen_level:.1f}%")
                    st.write(f"• Feed Rate: {st.session_state.clinker_feed_rate:.0f} t/hr")
                    st.write(f"• Alt Fuel Ratio: {st.session_state.clinker_alt_fuel_ratio:.0f}%")

def render_quality_control_tab():
    """Render quality control tab"""
    # (Unchanged - placeholder for brevity)
    pass  # Replace with original code

def render_alt_fuels_tab():
    """Render alternative fuels optimization tab"""
    # (Unchanged - placeholder for brevity)
    pass  # Replace with original code

def render_utilities_tab():
    """Render plant utilities optimization tab"""
    # (Unchanged - placeholder for brevity)
    pass  # Replace with original code

def render_reports_tab():
    """Render comprehensive reports tab"""
    # (Unchanged - placeholder for brevity)
    pass  # Replace with original code

def main():
    """Main application function"""
    
    # Initialize optimizers
    initialize_optimizers()

    if 'email_notifications_enabled' not in st.session_state:
        st.session_state.email_notifications_enabled = False
    
    if 'email_notifier' not in st.session_state:
        st.session_state.email_notifier = None
    
    # Sidebar navigation
    st.sidebar.title("🏭 Navigation")
    st.sidebar.markdown("---")
    
    # Main navigation
    nav_option = st.sidebar.radio(
        "Select Module:",
        ["🏠 Dashboard Overview", "🔨 Raw Materials", "🔥 Clinker Production", 
         "🔬 Quality Control", "🌱 Alternative Fuels", "⚡ Plant Utilities", 
         "📋 Reports & Analytics"],
        key="main_nav"
    )
    
    # System status in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 System Status")
    
    status_items = [
        ("🟢", "Raw Mill", "Online"),
        ("🟢", "Kiln", "Optimal"),
        ("🟡", "Cement Mill", "Warning"),
        ("🟢", "Power Systems", "Normal"),
        ("🟢", "Quality Lab", "Active")
    ]
    
    for indicator, system, status in status_items:
        st.sidebar.write(f"{indicator} **{system}**: {status}")
    
    # Quick stats
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Quick Stats")
    st.sidebar.metric("Production Today", "2,850 tons")
    st.sidebar.metric("Energy Efficiency", "85.2 kWh/t")
    st.sidebar.metric("Quality Score", "94.2%")
    
    # Main content area
    if nav_option == "🏠 Dashboard Overview":
        create_dashboard_overview()
        
        # Recent alerts and notifications
        st.subheader("🚨 Recent Alerts & Notifications")
        
        alerts = [
            ("🟡", "MEDIUM", "Raw mill vibration levels elevated - monitoring required"),
            ("🟢", "INFO", "Alternative fuel ratio target achieved (28.5%)"),
            ("🟡", "MEDIUM", "Cement mill power consumption 5% above normal"),
            ("🟢", "INFO", "Quality test results: All parameters within specification"),
            ("🔴", "HIGH", "Kiln oxygen level fluctuation detected - immediate attention needed")
        ]
        
        for indicator, priority, message in alerts:
            if priority == "HIGH":
                st.markdown(f'<div class="alert-danger">{indicator} **{priority}**: {message}</div>', 
                           unsafe_allow_html=True)
            elif priority == "MEDIUM":
                st.markdown(f'<div class="alert-warning">{indicator} **{priority}**: {message}</div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-success">{indicator} **{priority}**: {message}</div>', 
                           unsafe_allow_html=True)
    
    elif nav_option == "🔨 Raw Materials":
        render_raw_materials_tab()
    
    elif nav_option == "🔥 Clinker Production":
        render_clinker_tab()
    
    elif nav_option == "🔬 Quality Control":
        render_quality_control_tab()
    
    elif nav_option == "🌱 Alternative Fuels":
        render_alt_fuels_tab()
    
    elif nav_option == "⚡ Plant Utilities":
        render_utilities_tab()
    
    elif nav_option == "📋 Reports & Analytics":
        render_reports_tab()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🏭 <strong>Cement Plant AI Optimization Platform</strong> v2.1.0</p>
        <p>Powered by Advanced Machine Learning & AI Analytics</p>
        <p><em>Optimizing cement production for efficiency, quality, and sustainability</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()