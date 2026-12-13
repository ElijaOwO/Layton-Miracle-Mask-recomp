"""Allows pyctr to run without boot9.bin/keys when the image is already decrypted."""
import sys
from collections import defaultdict

class FakeCrypto:
    key_normal = defaultdict(lambda: bytes(16))
    key_x = defaultdict(lambda: bytes(16))

    def __init__(self, *a, **k):
        pass

    def set_keyslot(self, *a, **k):
        pass

    def set_normal_key(self, *a, **k):
        pass

    def create_ctr_io(self, *a, **k):
        raise RuntimeError("FakeCrypto: image does not appear to be decrypted")

    def create_ctr_cipher(self, *a, **k):
        raise RuntimeError("FakeCrypto: image does not appear to be decrypted")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class GameCCI:
    """Minimal stand-in for pyctr's CCIReader that opens only partition 0
    (the game NCCH). Retail cartridges carry a system-update partition
    (index 7) that GodMode9 may leave encrypted; CCIReader would try to parse
    it and fail on its RomFS. Only `.contents[0]` is provided, which is all
    the tools use."""

    def __init__(self, path):
        import struct
        from pyctr.fileio import SubsectionIO
        from pyctr.type.ncch import NCCHReader
        self._f = open(path, "rb")
        head = self._f.read(0x200)
        if head[0x100:0x104] != b"NCSD":
            self._f.close()
            raise ValueError("not a .3ds (NCSD) image: %s" % path)
        mu = 0x200 << head[0x188 + 6]
        off, size = struct.unpack_from("<II", head, 0x120)
        sub = SubsectionIO(self._f, off * mu, size * mu)
        self.contents = {0: NCCHReader(sub, assume_decrypted=True)}

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


def install():
    import pyctr  # noqa
    import pyctr.crypto  # noqa
    for name, mod in list(sys.modules.items()):
        if name.startswith('pyctr') and hasattr(mod, 'CryptoEngine'):
            setattr(mod, 'CryptoEngine', FakeCrypto)
    return FakeCrypto
