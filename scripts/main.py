"""Function printing python version."""
import os
import re

import discord
from discord.ext import commands
from dotenv import load_dotenv

from ai_requester import AIRequester

HOST = "localhost:5000"

URI = f"http://{HOST}/api/v1/generate"

load_dotenv()
TOKEN = os.getenv("DISCORD_TOKEN") or ""
bot = commands.Bot(command_prefix="!", intents=discord.Intents.all())


def run(prompt: str, name: str):
    """Function printing python version."""


# airequester = AIRequester()


@bot.event
async def on_message(message):
    # print(message.channel.id)
    if message.author != bot.user and message.channel.id == 1107263696679481474:
        await message.channel.send("message goes here")
    await bot.process_commands(message)


@bot.command(name="Aurora", help="get a response from an IA character named Aurora")
async def aurora(ctx, *, arg):
    """get a response from an IA character named Aurora"""
    async with ctx.typing():
        message = AIRequester(
            ctx.message.author.display_name.capitalize(), "Aurora", arg
        ).prompt()
        # message = str(message).replace("*", "``")
        await ctx.send(f"<@{ctx.message.author.id}>,{message}")


@bot.command(name="EVAI", help="get a response from an IA assistant named EVAI")
async def evai(ctx, *, arg):
    """get a response from an IA assistant named EVAI"""
    async with ctx.typing():
        message = AIRequester(ctx.message.author.display_name.capitalize(), "EVAI", arg)
        message = str(message).replace("*", "``")
        await ctx.send(f"<@{ctx.message.author.id}>,{message}")


@bot.command(name="Olivia", help="get a response from an IA character named Olivia")
async def olivia(ctx, *, arg):
    """get a response from an IA character named Olivia"""
    async with ctx.typing():
        message = AIRequester(
            ctx.message.author.display_name.capitalize(), "Dr. Olivia Chen", arg
        ).prompt()
        message = str(message).replace("*", "``")
        await ctx.send(f"<@{ctx.message.author.id}>,{message}")


bot.run(TOKEN)
