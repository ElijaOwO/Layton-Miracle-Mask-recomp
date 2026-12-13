"""Game profiles: which cartridge dumps the tools recognise.

Program ID and product code are stored unencrypted in the NCCH header
(0x118, 0x150). The SHA-256 of the (compressed) ExeFS .code identifies the
dump that each game's addresses were taken from. No game content here, only
checksums.

Miracle Mask is the only profile (and the default).

Versions: every region of a game shares the product code up to the last letter
(CTR-P-AKK + region). The profile's own `product`/`code_sha256` describe the
one *tested* version, the dump the seed file's addresses come from. Any other
region, or the same region with a different code hash, is an *untested*
version: it is accepted, but built without the seed file (the seeds are
function addresses of the tested code and wrong for other code).
"""

# Region letter of a product code (CTR-P-XXXR) -> name
REGION_NAMES = {"E": "North American", "J": "Japanese", "K": "Korean",
                "C": "Chinese", "W": "Taiwanese", "P": "European"}

GAMES = {
    "miracle_mask": {
        "title": "Professor Layton and the Miracle Mask",
        "product": "CTR-P-AKKP",
        "program_id": 0x00040000000A8600,
        "code_sha256": "849faf2f43a8a78f359d22399da1311e134046233e35f795efe2fccdf552e94b",
        "rom": "Professor Layton and the Miracle Mask.3ds",
        "seeds": "recomp/seeds_miracle_mask.txt",
    },
}

DEFAULT_GAME = "miracle_mask"   # project scope: Miracle Mask only (docs: ProjectVision)


def prefix(game_id):
    """Product code without the region letter, e.g. CTR-P-AKK."""
    return GAMES[game_id]["product"][:-1]


def by_product(product):
    """Profile ID for an exact product code, or None."""
    for gid, g in GAMES.items():
        if g["product"] == product:
            return gid
    return None


def by_prefix(product):
    """Profile ID whose product code matches except for the region, or None."""
    for gid, g in GAMES.items():
        if len(product) == len(g["product"]) and product.startswith(prefix(gid)):
            return gid
    return None


def region_name(product):
    """Human-readable region of a product code, e.g. "North American"."""
    letter = product[-1:] or "?"
    return REGION_NAMES.get(letter, "unknown region '%s'" % letter)
