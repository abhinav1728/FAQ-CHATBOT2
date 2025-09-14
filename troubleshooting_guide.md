# Telegram Bot Troubleshooting Guide

## Multi-Device Access Issues

### Problem: Bot works on your system but not on other devices (phones, laptops)

### Root Causes & Solutions:

#### 1. **Bot Token Issues**
- **Problem**: Invalid or expired bot token
- **Solution**: 
  - Verify bot token in `main.py` (line 93)
  - Check if bot is active on @BotFather
  - Regenerate token if needed

#### 2. **Internet Connectivity**
- **Problem**: Bot server needs internet access
- **Solution**:
  - Ensure your system has stable internet connection
  - Check firewall settings
  - Verify Telegram API access

#### 3. **Multiple Bot Instances**
- **Problem**: Bot running on multiple systems simultaneously
- **Solution**:
  - Stop bot on other systems
  - Only run one instance at a time
  - Use `/status` command to check if bot is running

#### 4. **Network Configuration**
- **Problem**: Local network restrictions
- **Solution**:
  - Bot uses Telegram's servers (not local network)
  - No port forwarding needed
  - Works from any device with internet

### How to Test Multi-Device Access:

1. **Start the bot on your system:**
   ```bash
   python main.py
   ```

2. **Check bot status:**
   - Look for "Bot connected successfully!" message
   - Note the bot username (e.g., @your_bot_name)

3. **Test from other devices:**
   - Open Telegram on phone/laptop
   - Search for your bot username
   - Send `/start` command
   - Test with a question

### Debugging Steps:

#### Step 1: Check Bot Connection
```bash
python -c "from telegram import Bot; bot = Bot('YOUR_BOT_TOKEN'); print(bot.get_me())"
```

#### Step 2: Check Logs
- Look for error messages in console
- Check if "Bot connected successfully!" appears
- Monitor for connection errors

#### Step 3: Test Commands
- `/start` - Should show welcome message
- `/status` - Should show bot status
- `/help` - Should show help information

### Common Error Messages & Solutions:

#### "Failed to connect to Telegram bot"
- **Cause**: Invalid token or no internet
- **Solution**: Check token and internet connection

#### "Bot is not properly initialized"
- **Cause**: Chatbot instance creation failed
- **Solution**: Check data folder and dependencies

#### "No response from bot"
- **Cause**: Bot not running or crashed
- **Solution**: Restart the bot

### Best Practices:

1. **Always check bot status before testing**
2. **Use only one bot instance at a time**
3. **Keep the bot running continuously**
4. **Monitor console for error messages**
5. **Test with `/status` command first**

### Advanced Troubleshooting:

#### Check Bot Webhook Status:
```python
from telegram import Bot
bot = Bot('YOUR_BOT_TOKEN')
print(bot.get_webhook_info())
```

#### Test API Connection:
```python
from telegram import Bot
bot = Bot('YOUR_BOT_TOKEN')
try:
    updates = bot.get_updates()
    print("API connection successful")
except Exception as e:
    print(f"API connection failed: {e}")
```

### Contact Information:
- Check bot logs for detailed error messages
- Ensure all dependencies are installed
- Verify internet connectivity
- Test with different devices and networks
