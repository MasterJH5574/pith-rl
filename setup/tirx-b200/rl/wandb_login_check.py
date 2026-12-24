"""Check that W&B accepts this account's stored credentials for a host before an online run starts.

wandb resolves the key itself (the netrc NETRC names, else ~/.netrc) and verifies it with the server;
no key is ever passed here. Exits 0 when logged in, 2 otherwise.
usage: python wandb_login_check.py [host, default https://api.forge.coreweave.com]
"""
import os
import shutil
import sys
import tempfile

host = sys.argv[1] if len(sys.argv) > 1 else 'https://api.forge.coreweave.com'
# A throwaway settings directory, so the check never rewrites the shared account's W&B settings.
settings = tempfile.mkdtemp(prefix='wandb-login-check-')
os.environ['WANDB_CONFIG_DIR'] = settings
os.environ['WANDB_BASE_URL'] = host
try:
    import wandb
    ok = wandb.login(host=host, relogin=False, verify=True)
except Exception as error:  # a missing, rejected or unreachable login
    print(f'W&B login to {host} failed: {error!r}', file=sys.stderr)
    sys.exit(2)
finally:
    shutil.rmtree(settings, ignore_errors=True)
if ok is False:
    print(f'W&B login to {host} returned False', file=sys.stderr)
    sys.exit(2)
print(f'W&B login to {host} verified')
