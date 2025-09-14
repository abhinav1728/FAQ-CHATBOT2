#!/usr/bin/env python3
"""
Test bot connection and multi-device access
"""

from telegram import Bot
import asyncio

async def test_bot_connection():
    """Test if bot is accessible from other devices"""
    bot_token = "8124886700:AAHfWWEdAc8U6IF08Pj-UHvEmsg_ynxYN38"
    
    try:
        # Create bot instance
        bot = Bot(token=bot_token)
        
        # Get bot information
        print("Testing bot connection...")
        bot_info = await bot.get_me()
        
        print("✅ Bot connection successful!")
        print(f"Bot name: {bot_info.first_name}")
        print(f"Bot username: @{bot_info.username}")
        print(f"Bot ID: {bot_info.id}")
        print(f"Can join groups: {bot_info.can_join_groups}")
        print(f"Can read all group messages: {bot_info.can_read_all_group_messages}")
        print(f"Supports inline queries: {bot_info.supports_inline_queries}")
        
        # Test getting updates
        print("\nTesting updates...")
        try:
            updates = await bot.get_updates()
            print(f"✅ Updates retrieved successfully! Found {len(updates)} updates")
        except Exception as e:
            print(f"⚠️ Could not retrieve updates: {e}")
        
        # Test webhook info
        print("\nTesting webhook info...")
        try:
            webhook_info = await bot.get_webhook_info()
            print(f"Webhook URL: {webhook_info.url}")
            print(f"Has custom certificate: {webhook_info.has_custom_certificate}")
            print(f"Pending update count: {webhook_info.pending_update_count}")
        except Exception as e:
            print(f"⚠️ Could not retrieve webhook info: {e}")
        
        print("\n🎉 Bot is ready for multi-device access!")
        print(f"Share this bot with others: @{bot_info.username}")
        print("Users can search for this bot in Telegram and start chatting!")
        
    except Exception as e:
        print(f"❌ Bot connection failed: {e}")
        print("\nTroubleshooting steps:")
        print("1. Check your internet connection")
        print("2. Verify the bot token is correct")
        print("3. Make sure the bot is not running on multiple instances")
        print("4. Check if @BotFather shows the bot as active")

if __name__ == "__main__":
    asyncio.run(test_bot_connection())
