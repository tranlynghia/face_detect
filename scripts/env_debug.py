import os, sys
print('CWD:', os.getcwd())
print('sys.path[0]:', sys.path[0])
print('Top-level files:')
for f in sorted(os.listdir('.')):
    print('  ', f)
