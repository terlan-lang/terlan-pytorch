"""Build a real Python OrderedDict pickle around the small native tensor fixture.

Python stand-ins preserve the standard torch tensor/storage reduction protocol;
no PyTorch installation is needed to generate this format regression fixture.
"""
import collections
import io
import pathlib
import pickle
import sys
import types
import zipfile

root = pathlib.Path(__file__).resolve().parents[1]
torch = types.ModuleType('torch')
utils = types.ModuleType('torch._utils')
sys.modules['torch'] = torch
sys.modules['torch._utils'] = utils
torch._utils = utils
for name in ['FloatStorage', 'LongStorage', 'BFloat16Storage']:
    setattr(torch, name, type(name, (), {'__module__': 'torch'}))

class Storage:
    def __init__(self, identity):
        self.identity = identity

class Tensor:
    def __init__(self, args):
        self.args = args
    def __reduce__(self):
        return utils._rebuild_tensor_v2, self.args

def rebuild(*args):
    return Tensor(args)
rebuild.__module__ = 'torch._utils'
rebuild.__name__ = rebuild.__qualname__ = '_rebuild_tensor_v2'
utils._rebuild_tensor_v2 = rebuild

class Reader(pickle.Unpickler):
    def persistent_load(self, identity):
        return Storage(identity)
    def find_class(self, module, name):
        if (module, name) == ('torch.jit._pickle', 'restore_type_tag'):
            return lambda value, tag: value
        return super().find_class(module, name)

class Writer(pickle.Pickler):
    def persistent_id(self, value):
        return value.identity if isinstance(value, Storage) else None

with zipfile.ZipFile(root / 'fixtures/models/checkpoint-weights.pth') as source:
    weights = collections.OrderedDict(Reader(io.BytesIO(source.read('archive/data.pkl'))).load())
    weights._metadata = collections.OrderedDict([('', {'version': 1}), ('layer', {'version': 1})])
    # Include byte-pattern decoys in a key: normalization must parse opcodes,
    # not globally replace the OrderedDict text or the BUILD opcode.
    weights['collections\nOrderedDict\nb'] = weights['half']
    def write_fixture(name, value, truncate=False):
        buffer = io.BytesIO()
        Writer(buffer, protocol=2).dump(value)
        data = buffer.getvalue()[:-1] if truncate else buffer.getvalue()
        with zipfile.ZipFile(root / 'fixtures/models' / name, 'w') as target:
            for record in source.namelist():
                target.writestr(record, data if record == 'archive/data.pkl' else source.read(record))
    write_fixture('checkpoint-ordered.pth', weights)
    write_fixture('checkpoint-truncated.pth', weights, truncate=True)
    weights.unexpected_state = 1
    write_fixture('checkpoint-unsupported-state.pth', weights)
print('wrote OrderedDict state_dict fixtures with metadata, shared storage, and rejected states')
