# What a GPU script can see: only its own files in /work, no network, no host home.
import os
import socket

print('work', sorted(os.listdir('/work')))
print('opt', sorted(os.listdir('/opt')))
print('uid', os.getuid())
try:
    socket.create_connection(('1.1.1.1', 53), timeout=3)
    print('network open')
except OSError as error:
    print('network blocked', type(error).__name__)
# kcoral binds its own read-only runtime (its virtual environment may live under /home).
visible = [os.path.join(root, d) for root, dirs, _ in os.walk('/home') for d in dirs][:8]
print('home entries', visible)
