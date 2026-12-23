"""The optional edit_file tool: replace one exact, unique string in a file under /workspace.

Enabled by "edit_tool": true in TIRX_RL_CONFIG (generate.py). Without it the harness offers only
run_command, evaluate and submit, exactly as before.

The edit runs inside the sandbox through the ordinary command path (environment.run), so the
validated executor files are unchanged: the harness builds a fixed /usr/bin/python3 program and
passes the model's arguments to it as one base64 argument, never as shell text. The program
resolves symlinks and refuses files outside the workspace, refuses an old_string that matches zero
or several times, and otherwise replaces the file atomically (same directory, same mode).

The observation has run_command's shape (exit_code, timed_out, truncated, output), so the episode
loop, observation caps and compaction treat it like any other tool result.
"""
import base64
import json
import posixpath
import shlex

WORKSPACE = '/workspace'
# One bash -c argument is limited to 128 KiB (MAX_ARG_STRLEN); stay well below it.
MAX_COMMAND_BYTES = 100_000

EDIT_TOOL = {"type": "function", "function": {"name": "edit_file",
    "description": ("Replace one exact occurrence of old_string with new_string in an existing text "
                    "file under /workspace. old_string must match the file exactly, including "
                    "indentation and whitespace, and occur exactly once: include a line or two of "
                    "surrounding context to make it unique. If it matches zero or several times, "
                    "nothing changes and the error says why. The result shows the edited lines with "
                    "line numbers. Create new files with run_command."),
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "File to edit, e.g. /workspace/kernel.py"},
        "old_string": {"type": "string", "description": "Exact current text to replace; must occur exactly once"},
        "new_string": {"type": "string", "description": "Replacement text (empty deletes old_string)"}},
        "required": ["path", "old_string", "new_string"]}}}

ARGUMENTS = frozenset(EDIT_TOOL['function']['parameters']['required'])

INSTRUCTIONS = (
    "File edits: edit_file changes part of a file without rewriting the rest. Keep old_string short but "
    "unique: the lines you change plus a line of context. The result shows the edited lines, so there is no "
    "need to print the file again. Use run_command (for example a heredoc or cp) to create a new file or to "
    "replace most of one.")
# The entry of edit_file in the instructions' list of tools, before that of evaluate.
TOOL_LINE = '- edit_file: replaces one exact piece of text in a file under /workspace.\n'
NEXT_TOOL = '- evaluate: '

# With "workflow_note": true (needs edit_tool), the paragraph after INSTRUCTIONS; an A/B arm.
WORKFLOW_NOTE = (
    "A good way to work: write a complete first version of /workspace/kernel.py early in one write, "
    "check it, then fix problems with small edit_file changes instead of rewriting the whole file.")

# Runs as /usr/bin/python3 -I -c SCRIPT PAYLOAD inside the sandbox. Standard library only.
SCRIPT = r'''
import base64, json, os, sys, tempfile

def done(ok, message):
    print(json.dumps({"ok": ok, "message": message}))
    sys.exit(0 if ok else 1)

def numbered(lines, first):
    return "".join("%6d\t%s\n" % (first + i, line) for i, line in enumerate(lines))

request = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
root, path = os.path.realpath(request["root"]), request["path"]
old, new = request["old"], request["new"]
real = os.path.realpath(path)
if not real.startswith(root.rstrip("/") + "/"):
    done(False, "%s resolves to %s, outside %s. edit_file only edits files under %s." % (path, real, root, root))
if not os.path.exists(real):
    done(False, "%s does not exist. Create it with run_command first, then edit it." % path)
if not os.path.isfile(real):
    done(False, "%s is not a regular file." % path)
try:
    with open(real, encoding="utf-8", newline="") as stream:
        text = stream.read()
except UnicodeDecodeError:
    done(False, "%s is not UTF-8 text; edit it with run_command." % path)
starts, at = [], text.find(old)
while at >= 0:
    starts.append(at)
    at = text.find(old, at + 1)
lines = text.split("\n")
if not starts:
    wanted = [line.strip() for line in old.strip("\n").split("\n")]
    near = [i + 1 for i in range(len(lines) - len(wanted) + 1)
            if [line.strip() for line in lines[i:i + len(wanted)]] == wanted]
    message = "old_string was not found in %s; nothing changed." % path
    if near:
        message += (" Text that differs only in indentation or surrounding whitespace starts at line %s. "
                    "Copy old_string exactly as the file has it, e.g. sed -n '%d,%dp' %s."
                    % (", ".join(map(str, near[:5])), near[0], near[0] + len(wanted) - 1, path))
    else:
        message += " Read the current text (rg -n or sed -n) and copy it exactly, including indentation."
    done(False, message)
if len(starts) > 1:
    where = [text.count("\n", 0, s) + 1 for s in starts]
    done(False, "old_string matches %d times in %s (at lines %s); nothing changed. Include more surrounding "
                "lines so that it matches exactly once." % (len(starts), path,
                ", ".join(map(str, where[:10])) + (", ..." if len(where) > 10 else "")))
start = starts[0]
updated = text[:start] + new + text[start + len(old):]
mode = os.stat(real).st_mode & 0o7777
handle, temporary = tempfile.mkstemp(dir=os.path.dirname(real), prefix=".edit-")
try:
    with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
        stream.write(updated)
    os.chmod(temporary, mode)
    os.replace(temporary, real)
except BaseException:
    if os.path.exists(temporary):
        os.unlink(temporary)
    raise
first = text.count("\n", 0, start) + 1
new_lines = updated.split("\n")
last = first + new.count("\n")
before = max(1, first - 2)
after = min(len(new_lines), last + 2)
if last - first + 1 > 10:
    shown = (numbered(new_lines[before - 1:first + 3], before)
             + "   ...\t(%d edited lines not shown)\n" % (last - first + 1 - 8)
             + numbered(new_lines[last - 4:after], last - 3))
else:
    shown = numbered(new_lines[before - 1:after], before)
done(True, "Edited %s at line %d; the file now has %d lines. Edited region:\n%s"
     % (path, first, len(new_lines) - (new_lines[-1] == ""), shown))
'''


def configure(config, tools, instructions):
    """(enabled, tools, instructions) for an RL config: unchanged unless "edit_tool" is true, which
    lists edit_file after run_command, in the tools and (TOOL_LINE) in the instructions, and appends INSTRUCTIONS; "workflow_note": true (requires
    edit_tool) appends WORKFLOW_NOTE as the paragraph right after them."""
    enabled = config.get('edit_tool', False)
    if not isinstance(enabled, bool):
        raise ValueError('edit_tool must be true or false')
    workflow = config.get('workflow_note', False)
    if not isinstance(workflow, bool):
        raise ValueError('workflow_note must be true or false')
    if workflow and not enabled:
        raise ValueError('workflow_note requires edit_tool')
    if not enabled:
        return False, tools, instructions
    added = INSTRUCTIONS + ('\n\n' + WORKFLOW_NOTE if workflow else '')
    if instructions.count('\n' + NEXT_TOOL) != 1:
        raise ValueError('The instructions lack the list of tools that edit_tool extends')
    instructions = instructions.replace('\n' + NEXT_TOOL, '\n' + TOOL_LINE + NEXT_TOOL)
    return True, [tools[0], EDIT_TOOL, *tools[1:]], instructions + '\n\n' + added


def refused(message):
    return {'exit_code': 1, 'timed_out': False, 'truncated': False, 'output': message}


def edit_command(arguments, workspace=WORKSPACE):
    """(command, None) for the sandbox, or (None, observation) when the edit is refused here."""
    path = arguments['path']
    if not path.strip() or '\0' in path:
        return None, refused('edit_file needs a file path under /workspace, e.g. /workspace/kernel.py.')
    resolved = posixpath.normpath(posixpath.join(workspace, path))
    if not resolved.startswith(workspace.rstrip('/') + '/'):
        return None, refused(f'{path} is outside {workspace}; edit_file only edits files under {workspace}. Nothing changed.')
    if not arguments['old_string']:
        return None, refused('old_string is empty. Give the exact text to replace; '
                             'create a new file with run_command instead.')
    if arguments['old_string'] == arguments['new_string']:
        return None, refused('old_string and new_string are identical; nothing changed.')
    payload = base64.b64encode(json.dumps({'root': workspace, 'path': resolved,
        'old': arguments['old_string'], 'new': arguments['new_string']}).encode()).decode()
    command = f'/usr/bin/python3 -I -c {shlex.quote(SCRIPT)} {payload}'
    if len(command.encode()) > MAX_COMMAND_BYTES:
        return None, refused('This edit is too large for one edit_file call. Split it into smaller edits, '
                             'or write the file with run_command.')
    return command, None


def edit_observation(result):
    """The sandbox result of edit_command as the model's observation (run_command's shape)."""
    line = (result.get('output') or '').strip().rsplit('\n', 1)[-1]
    try:
        reply = json.loads(line)
        message = reply['message']
        ok = reply['ok']
    except (ValueError, KeyError, TypeError):
        # Timeout, a killed process or an unexpected crash: show what the sandbox returned.
        return {**result, 'output': 'edit_file did not complete; the file may be unchanged. '
                                    + (result.get('output') or '')}
    return {'exit_code': 0 if ok and not result.get('exit_code') else 1,
            'timed_out': bool(result.get('timed_out')), 'truncated': False, 'output': message}


async def edit_file(environment, arguments, workspace=WORKSPACE):
    command, observation = edit_command(arguments, workspace)
    if observation is not None:
        return observation
    return edit_observation(await environment.run(command))
