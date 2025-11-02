import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import os
import threading
import asyncio
import websockets
import json

class PlantEmailNotifier:
    """
    Email notification system for cement plant operations
    Triggers email alerts when critical parameters are adjusted
    """
    
    def __init__(self, smtp_server=None, smtp_port=587, 
                 sender_email=None, sender_password=None,
                 admin_email=None):
        """
        Initialize email notifier
        
        Args:
            smtp_server: SMTP server address (e.g., 'smtp.gmail.com')
            smtp_port: SMTP port (default 587 for TLS)
            sender_email: Email address to send from
            sender_password: Email password or app-specific password
            admin_email: Admin email address to receive notifications
        """
        # Hardcoded email configuration - Replace with your actual credentials
        self.smtp_server = smtp_server or 'smtp.gmail.com'
        self.smtp_port = smtp_port or 587
        self.sender_email = sender_email or 'dummy.sagarp@gmail.com'  # REPLACE THIS
        self.sender_password = sender_password or 'uphsqujlveajptri'  # REPLACE THIS
        self.admin_email = admin_email or 'sagarpimple16@gmail.com'  # REPLACE THIS
        
        # WebSocket server settings
        self.ws_host = 'localhost'
        self.ws_port = 8765
        self.ws_server = None
        
    def send_raw_materials_alert(self, plant_data):
        """
        Send email alert with raw materials parameter details
        
        Args:
            plant_data: Dictionary containing plant parameters
        """
        print("\n" + "="*50)
        print("📧 ATTEMPTING TO SEND EMAIL")
        print("="*50)
        print(f"SMTP Server: {self.smtp_server}")
        print(f"SMTP Port: {self.smtp_port}")
        print(f"Sender Email: {self.sender_email}")
        print(f"Admin Email: {self.admin_email}")
        print(f"Password Set: {'Yes' if self.sender_password else 'No'}")
        print("="*50 + "\n")
        
        try:
            # Validate configuration
            if not self.sender_email or not self.sender_password or not self.admin_email:
                print("❌ ERROR: Email configuration is incomplete!")
                print(f"   Sender: {self.sender_email}")
                print(f"   Password: {'Set' if self.sender_password else 'NOT SET'}")
                print(f"   Admin: {self.admin_email}")
                return False
            
            # Create message
            msg = MIMEMultipart('alternative')
            msg['Subject'] = f'🏭 Raw Materials Alert - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
            msg['From'] = self.sender_email
            msg['To'] = self.admin_email
            
            print("✓ Email message created")
            
            # Create HTML email body
            html_body = self._create_html_email(plant_data)
            print("✓ HTML body generated")
            
            # Attach HTML content
            html_part = MIMEText(html_body, 'html')
            msg.attach(html_part)
            print("✓ HTML attached to message")
            
            # Send email
            print(f"→ Connecting to {self.smtp_server}:{self.smtp_port}...")
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=10) as server:
                print("✓ Connected to SMTP server")
                
                server.starttls()
                print("✓ TLS started")
                
                print(f"→ Logging in as {self.sender_email}...")
                server.login(self.sender_email, self.sender_password)
                print("✓ Login successful")
                
                print(f"→ Sending email to {self.admin_email}...")
                server.send_message(msg)
                print("✓ Email sent!")
                
            print(f"\n✅ Email sent successfully to {self.admin_email}\n")
            return True
            
        except smtplib.SMTPAuthenticationError as e:
            print(f"\n❌ AUTHENTICATION FAILED: {e}")
            print("   Check your email and app password!")
            print("   For Gmail: Make sure you're using an App Password, not your regular password")
            return False
        except smtplib.SMTPException as e:
            print(f"\n❌ SMTP ERROR: {e}")
            return False
        except Exception as e:
            print(f"\n❌ Email sending failed: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _create_html_email(self, data):
        """Create HTML formatted email body"""
        
        # Determine status indicators
        blaine_status = "✅ In Range" if abs(data.get('current_blaine', 0) - data.get('target_blaine', 0)) <= data.get('tolerance', 100) else "⚠️ Out of Range"
        energy_status = "✅ Efficient" if data.get('energy', 100) < 80 else "⚠️ High Consumption"
        
        # Build AI status section if present
        ai_section = ""
        if 'ai_enabled' in data:
            ai_status_text = 'Enabled ✅' if data.get('ai_enabled', False) else 'Disabled ⭕'
            last_adjustment_row = ""
            if data.get('last_adjustment'):
                last_adjustment_row = f"""
                        <div class="param-row">
                            <span class="param-label">Last AI Action:</span>
                            <span class="param-value">{data.get('last_adjustment', 'No recent adjustments')}</span>
                        </div>"""
            
            ai_section = f"""
                    <div class="section">
                        <div class="section-title">🤖 AI Agent Status</div>
                        <div class="param-row">
                            <span class="param-label">AI Control:</span>
                            <span class="param-value">{ai_status_text}</span>
                        </div>{last_adjustment_row}
                    </div>"""
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    background-color: #f4f4f4;
                    padding: 20px;
                }}
                .container {{
                    max-width: 700px;
                    margin: 0 auto;
                    background-color: white;
                    border-radius: 10px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                    overflow: hidden;
                }}
                .header {{
                    background: linear-gradient(135deg, #1f77b4, #2c5aa0);
                    color: white;
                    padding: 30px;
                    text-align: center;
                }}
                .header h1 {{
                    margin: 0;
                    font-size: 28px;
                }}
                .content {{
                    padding: 30px;
                }}
                .section {{
                    margin-bottom: 25px;
                    padding: 20px;
                    background-color: #f8f9fa;
                    border-radius: 8px;
                    border-left: 4px solid #1f77b4;
                }}
                .section-title {{
                    font-size: 18px;
                    font-weight: bold;
                    color: #1f77b4;
                    margin-bottom: 15px;
                    display: flex;
                    align-items: center;
                }}
                .param-row {{
                    display: flex;
                    justify-content: space-between;
                    padding: 10px 0;
                    border-bottom: 1px solid #e0e0e0;
                }}
                .param-row:last-child {{
                    border-bottom: none;
                }}
                .param-label {{
                    font-weight: 600;
                    color: #333;
                }}
                .param-value {{
                    color: #555;
                    font-weight: 500;
                }}
                .status {{
                    display: inline-block;
                    padding: 5px 12px;
                    border-radius: 20px;
                    font-size: 14px;
                    font-weight: 600;
                }}
                .status-good {{
                    background-color: #d4edda;
                    color: #155724;
                }}
                .status-warning {{
                    background-color: #fff3cd;
                    color: #856404;
                }}
                .footer {{
                    background-color: #f8f9fa;
                    padding: 20px;
                    text-align: center;
                    font-size: 12px;
                    color: #666;
                }}
                .timestamp {{
                    color: #888;
                    font-size: 14px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🏭 Raw Materials Process Alert</h1>
                    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
                
                <div class="content">
                    <!-- Performance Metrics -->
                    <div class="section">
                        <div class="section-title">📊 Performance Metrics</div>
                        <div class="param-row">
                            <span class="param-label">Current Blaine Fineness:</span>
                            <span class="param-value">{data.get('current_blaine', 0):.0f} cm²/g</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Target Blaine Fineness:</span>
                            <span class="param-value">{data.get('target_blaine', 0):.0f} cm²/g</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Status:</span>
                            <span class="status {'status-good' if 'In Range' in blaine_status else 'status-warning'}">{blaine_status}</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Energy Consumption:</span>
                            <span class="param-value">{data.get('energy', 0):.1f} kWh/t</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Energy Status:</span>
                            <span class="status {'status-good' if 'Efficient' in energy_status else 'status-warning'}">{energy_status}</span>
                        </div>
                    </div>
                    
                    <!-- Mill Operation -->
                    <div class="section">
                        <div class="section-title">⚙️ Mill Operation Parameters</div>
                        <div class="param-row">
                            <span class="param-label">Feed Rate:</span>
                            <span class="param-value">{data.get('feed_rate', 0):.1f} tons/hr</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Mill Load:</span>
                            <span class="param-value">{data.get('mill_load', 0):.1f}%</span>
                        </div>
                    </div>
                    
                    <!-- Material Properties -->
                    <div class="section">
                        <div class="section-title">🪨 Material Properties</div>
                        <div class="param-row">
                            <span class="param-label">Limestone Purity:</span>
                            <span class="param-value">{data.get('limestone_purity', 0):.1f}%</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Moisture Content:</span>
                            <span class="param-value">{data.get('moisture_content', 0):.1f}%</span>
                        </div>
                        <div class="param-row">
                            <span class="param-label">Hardness Index:</span>
                            <span class="param-value">{data.get('hardness_index', 0):.1f}</span>
                        </div>
                    </div>
                    
                    <!-- AI Status -->
                    {ai_section}
                </div>
                
                <div class="footer">
                    <p><strong>Cement Plant AI Optimization Platform</strong></p>
                    <p>This is an automated notification from the plant monitoring system</p>
                    <p>For support, contact: plant-operations@example.com</p>
                </div>
            </div>
        </body>
        </html>
        """
        return html
    
    async def websocket_handler(self, websocket, path):
        """Handle WebSocket connections and trigger email notifications"""
        try:
            async for message in websocket:
                print(f"📨 WebSocket received: {message[:100]}...")
                
                # Parse incoming data
                try:
                    data = json.loads(message)
                    
                    # Check if this is a raw materials update
                    if data.get('type') == 'raw_materials_update':
                        print("📧 Triggering email notification...")
                        
                        # Send email in separate thread to avoid blocking
                        threading.Thread(
                            target=self.send_raw_materials_alert,
                            args=(data.get('plant_data', {}),),
                            daemon=True
                        ).start()
                        
                        # Send acknowledgment back
                        await websocket.send(json.dumps({
                            'status': 'success',
                            'message': 'Email notification triggered',
                            'timestamp': datetime.now().isoformat()
                        }))
                        
                except json.JSONDecodeError as e:
                    print(f"❌ Invalid JSON: {e}")
                    await websocket.send(json.dumps({
                        'status': 'error',
                        'message': 'Invalid JSON format'
                    }))
                    
        except websockets.exceptions.ConnectionClosed:
            print("🔌 WebSocket connection closed")
    
    async def start_websocket_server(self):
        """Start WebSocket server"""
        try:
            self.ws_server = await websockets.serve(
                self.websocket_handler,
                self.ws_host,
                self.ws_port
            )
            print(f"🚀 WebSocket server started on ws://{self.ws_host}:{self.ws_port}")
            await asyncio.Future()  # Run forever
        except Exception as e:
            print(f"❌ WebSocket server error: {e}")
    
    def start_server_thread(self):
        """Start WebSocket server in a separate thread"""
        def run_server():
            asyncio.run(self.start_websocket_server())
        
        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()
        print(f"✅ WebSocket server thread started")


# Client-side WebSocket function for Streamlit
def send_websocket_notification(plant_data):
    """
    Send plant data via WebSocket to trigger email notification
    
    Args:
        plant_data: Dictionary with plant parameters
    """
    import asyncio
    import websockets
    
    async def send_data():
        try:
            uri = "ws://localhost:8765"
            async with websockets.connect(uri) as websocket:
                message = json.dumps({
                    'type': 'raw_materials_update',
                    'plant_data': plant_data,
                    'timestamp': datetime.now().isoformat()
                })
                
                await websocket.send(message)
                response = await websocket.recv()
                print(f"📬 Server response: {response}")
                return json.loads(response)
                
        except Exception as e:
            print(f"❌ WebSocket error: {e}")
            return {'status': 'error', 'message': str(e)}
    
    # Run in event loop
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(send_data())
        loop.close()
        return result
    except Exception as e:
        print(f"❌ Failed to send notification: {e}")
        return {'status': 'error', 'message': str(e)}


# Example usage and configuration
if __name__ == "__main__":
    """
    Setup Instructions:
    
    1. Install required packages:
       pip install websockets
    
    2. For Gmail, create an App Password:
       - Go to Google Account settings
       - Security > 2-Step Verification > App passwords
       - Generate a new app password for "Mail"
       - Use this password instead of your regular password
    
    3. Test the email first:
       python email_notification_module.py --test
    
    4. Start the WebSocket server:
       python email_notification_module.py
    """
    
    import sys
    
    # Test mode
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        print("🧪 TESTING EMAIL NOTIFICATION SYSTEM\n")
        
        # Initialize notifier
        notifier = PlantEmailNotifier()
        
        # Test data
        test_data = {
            'current_blaine': 3500,
            'target_blaine': 3600,
            'tolerance': 100,
            'energy': 75.5,
            'feed_rate': 120.5,
            'mill_load': 85.2,
            'limestone_purity': 95.5,
            'moisture_content': 2.1,
            'hardness_index': 7.5,
            'ai_enabled': True,
            'last_adjustment': 'Feed rate adjusted to 120.5 tons/hr'
        }
        
        # Try to send
        print("Sending test email...\n")
        result = notifier.send_raw_materials_alert(test_data)
        
        if result:
            print("\n✅ TEST PASSED - Email sent successfully!")
        else:
            print("\n❌ TEST FAILED - Email not sent. Check the errors above.")
        
        sys.exit(0)
    
    # Normal server mode
    # Initialize notifier
    notifier = PlantEmailNotifier()
    
    # Start WebSocket server
    print("🏭 Starting Cement Plant Email Notification System...")
    asyncio.run(notifier.start_websocket_server())