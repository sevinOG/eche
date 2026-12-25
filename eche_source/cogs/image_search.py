# image_search.py (SYMBOLS + SINGLE ROW + INVOKER ONLY + EMBED)

import discord
import aiohttp
import os
import random
from discord.ext import commands
from discord.ui import View, Button, Modal, TextInput

from core.debuglog import dprint

dprint(">>> [image_search] Module imported")

UNSPLASH_ACCESS = os.getenv("US_ACCESS_TOKEN")
UNSPLASH_SECRET = os.getenv("US_SECRET_TOKEN")

dprint(f">>> [image_search] UNSPLASH_ACCESS loaded: {bool(UNSPLASH_ACCESS)}")
dprint(f">>> [image_search] UNSPLASH_SECRET loaded: {bool(UNSPLASH_SECRET)}")


# =========================================================
# SEARCH MODAL
# =========================================================
class SearchModal(Modal, title="Image Search"):
    query_input = TextInput(
        label="Search Query",
        placeholder="e.g. mountains, cats, neon city...",
        required=True,
        max_length=100,
        style=discord.TextStyle.short
    )

    def __init__(self, navigator: "ImageNavigator"):
        super().__init__()
        self.navigator = navigator
        if navigator.query:
            self.query_input.default = navigator.query

    async def on_submit(self, interaction: discord.Interaction):
        query = self.query_input.value.strip()
        if not query:
            await interaction.response.send_message("Query cannot be empty.", ephemeral=True)
            return

        dprint(f">>> [SearchModal] New/updated query: {query}")

        try:
            results = await self.navigator.cog.unsplash_multi(query)
        except Exception as e:
            dprint(f">>> [SearchModal] Search failed: {e}")
            await interaction.response.send_message(
                "Could not reach Unsplash right now. Please try again in a moment.",
                ephemeral=True
            )
            return

        self.navigator.results = results or []
        self.navigator.query = query
        self.navigator.index = 0

        embed = self.navigator.build_embed()
        await interaction.response.edit_message(embed=embed, view=self.navigator)


# =========================================================
# IMAGE NAVIGATOR VIEW
# =========================================================
class ImageNavigator(View):
    def __init__(self, cog, results, query, author_id: int, index=0):
        super().__init__(timeout=60)
        self.cog = cog
        self.results = results
        self.query = query
        self.author_id = author_id
        self.index = index
        self.message = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.author_id:
            await interaction.response.send_message(
                "Only the person who ran the command can use these buttons.",
                ephemeral=True
            )
            return False
        return True

    def build_embed(self) -> discord.Embed:
        if not self.results:
            embed = discord.Embed(
                title="Image Search",
                description="**search here** → click the 🔍 button",
                color=discord.Color.blurple()
            )
            return embed

        photo = self.results[self.index]
        url = photo["urls"]["regular"]
        photographer = photo.get("user", {}).get("name", "Unknown")
        unsplash_link = photo.get("links", {}).get("html", "")

        embed = discord.Embed(
            title=f"Unsplash: {self.query}",
            color=discord.Color.blurple()
        )
        embed.set_image(url=url)
        embed.set_footer(text=f"{self.index + 1} / {len(self.results)}  •  Photo by {photographer}")
        if unsplash_link:
            embed.url = unsplash_link

        return embed

    async def update(self, interaction: discord.Interaction):
        embed = self.build_embed()
        await interaction.response.edit_message(embed=embed, view=self)

    async def on_timeout(self):
        dprint(">>> [ImageNavigator] Timeout reached — disabling buttons")

        for child in self.children:
            child.disabled = True
            child.style = discord.ButtonStyle.secondary

        try:
            if self.message:
                await self.message.edit(view=self)
        except Exception as e:
            dprint(f">>> [ImageNavigator] Timeout edit failed: {e}")

    # All buttons on the SAME row (row=0)
    @discord.ui.button(label="◀️", style=discord.ButtonStyle.secondary, row=0)
    async def last_button(self, interaction: discord.Interaction, button: Button):
        if not self.results:
            await interaction.response.send_message("No results yet. Use 🔍 first.", ephemeral=True)
            return

        if self.index > 0:
            self.index -= 1
            await self.update(interaction)
        else:
            await interaction.response.send_message("Already at the first image.", ephemeral=True)

    @discord.ui.button(label="🔀", style=discord.ButtonStyle.primary, row=0)
    async def random_button(self, interaction: discord.Interaction, button: Button):
        if not self.results:
            await interaction.response.send_message("No results yet. Use 🔍 first.", ephemeral=True)
            return

        self.index = random.randint(0, len(self.results) - 1)
        await self.update(interaction)

    @discord.ui.button(label="▶️", style=discord.ButtonStyle.secondary, row=0)
    async def next_button(self, interaction: discord.Interaction, button: Button):
        if not self.results:
            await interaction.response.send_message("No results yet. Use 🔍 first.", ephemeral=True)
            return

        if self.index < len(self.results) - 1:
            self.index += 1
            await self.update(interaction)
        else:
            await interaction.response.send_message("Already at the last image.", ephemeral=True)

    @discord.ui.button(label="🔍", style=discord.ButtonStyle.success, row=0)
    async def search_button(self, interaction: discord.Interaction, button: Button):
        modal = SearchModal(self)
        await interaction.response.send_modal(modal)


# =========================================================
# MAIN COG
# =========================================================
class ImageSearch(commands.Cog):
    def __init__(self, bot):
        self.bot = bot
        dprint(">>> [ImageSearch] Cog initialized")

    async def unsplash_multi(self, query: str, count=10):
        dprint(f">>> [unsplash_multi] Searching for: {query}")

        if not UNSPLASH_ACCESS:
            dprint(">>> [unsplash_multi] ERROR: Missing UNSPLASH_ACCESS")
            return None

        url = "https://api.unsplash.com/search/photos"
        params = {
            "query": query,
            "per_page": count,
            "orientation": "landscape",
            "client_id": UNSPLASH_ACCESS
        }

        timeout = aiohttp.ClientTimeout(total=12)

        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, params=params) as resp:
                    dprint(f">>> [unsplash_multi] Status: {resp.status}")
                    if resp.status != 200:
                        text = await resp.text()
                        dprint(f">>> [unsplash_multi] ERROR BODY: {text}")
                        try:
                            from core.audit import api_from_http
                            api_from_http("unsplash", resp, outcome="error")
                        except Exception:
                            pass
                        return None
                    data = await resp.json()
                    try:
                        from core.audit import api_from_http
                        api_from_http("unsplash", resp, data, outcome="success")
                    except Exception:
                        pass
        except Exception as e:
            dprint(f">>> [unsplash_multi] Connection error: {e}")
            try:
                from core.audit import api as audit_api
                audit_api("unsplash", outcome="error")
            except Exception:
                pass
            raise

        results = data.get("results", [])
        dprint(f">>> [unsplash_multi] Found {len(results)} results")
        return results

    @commands.command(name="image")
    async def image(self, ctx, *, query: str = None):
        dprint(f">>> [image] Triggered by {ctx.author} | Query: {query}")
        from core.announce import announce_tool_use

        await announce_tool_use(getattr(ctx, "channel", None), "image")

        if query:
            try:
                results = await self.unsplash_multi(query)
            except Exception:
                await ctx.send("Could not reach Unsplash right now. Please try again in a moment.")
                return

            if not results:
                await ctx.send("No images found.")
                return
        else:
            results = []
            query = ""

        view = ImageNavigator(self, results, query, author_id=ctx.author.id, index=0)
        embed = view.build_embed()

        msg = await ctx.send(embed=embed, view=view)
        view.message = msg


async def setup(bot):
    dprint(">>> [image_search] setup() called — adding Cog...")
    await bot.add_cog(ImageSearch(bot))
    dprint(">>> [image_search] Cog added successfully")