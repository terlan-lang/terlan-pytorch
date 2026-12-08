"""Exercise checkpoint failures and recovery through the native wire boundary."""
import base64
import subprocess
import sys
import pathlib

encode = lambda value: base64.b64encode(value.encode()).decode()
helper, fixture = sys.argv[1:]
with subprocess.Popen([helper], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:
    serial = 0

    def call(operation, *args):
        global serial
        serial += 1
        worker.stdin.write(f"call {serial} {encode(operation)} {' '.join(args)}\n")
        worker.stdin.flush()
        reply = worker.stdout.readline().strip()
        assert reply.startswith(f"reply {serial} 1 "), reply
        return reply.split(' ', 3)[3]

    def handle(reply):
        fields = reply.split()
        assert fields[0] == 'ok_handle', reply
        return 'h:' + ':'.join(fields[1:])

    for payload in [b'', b'PK\x03\x04', b'\x00\xff\x80']:
        reply = call('pytorch.checkpoint.decode', 'x:' + base64.b64encode(payload).decode())
        assert reply.startswith('err ' + encode('checkpoint_load_failed') + ' '), reply
    reply = call('pytorch.checkpoint.try_load', 's:' + encode(fixture + '.missing'))
    assert reply.startswith('result_err ' + encode('checkpoint_load_failed') + ' '), reply
    message = base64.b64decode(reply.split()[2]).decode()
    assert message and 'native_null_handle' not in message
    assert call('pytorch.checkpoint.load', 's:' + encode(fixture + '.missing')).startswith('err ' + encode('checkpoint_load_failed') + ' ')
    for filename in ['checkpoint-truncated.pth', 'checkpoint-unsupported-state.pth']:
        path = str(pathlib.Path(fixture).with_name(filename))
        reply = call('pytorch.checkpoint.try_load', 's:' + encode(path))
        assert reply.startswith('result_err ' + encode('checkpoint_load_failed') + ' '), reply
        assert 'unsupported or malformed checkpoint pickle' in base64.b64decode(reply.split()[2]).decode()
    checkpoint = handle(call('pytorch.checkpoint.load', 's:' + encode(fixture)))
    assert call('pytorch.checkpoint.tensor', checkpoint, 's:' + encode('missing')).startswith('err ')
    weight = handle(call('pytorch.checkpoint.tensor', checkpoint, 's:' + encode('layer.weight')))
    assert call('pytorch.checkpoint.dispose', checkpoint) == 'ok_unit'
    assert call('pytorch.tensor.shape', weight) == 'ok_ints 2,3'
    assert call('pytorch.checkpoint.names', checkpoint).startswith('err ')
    assert call('pytorch.tensor.dispose', weight) == 'ok_unit'
    worker.stdin.close()
    assert worker.wait(timeout=10) == 0
print('checkpoint wire errors, recovery, disposal, and retained tensors: PASS')
