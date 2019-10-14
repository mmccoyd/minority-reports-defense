## Copyright (C) 2109 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Helper file methods."""

from contextlib import suppress
import os

def link(base, sub_link, target):
  """Link from base/subs/link -> base/subs/target, remove link first."""
  #print(f'base: {base},  sub_link: {sub_link}, target: {target}')

  sub, link_ = os.path.split(sub_link)
  #print(f'base: {base}, sub: {sub}, link: {link_}, target: {target}')

  base = os.path.join(base, sub)
  #print(f'base: {base},  link: {link_}, target: {target}')

  link_ = os.path.join(base, link_)
  #print(f'link: {link_}')

  with suppress(FileNotFoundError):
    os.remove(link_)

  t_head, t_tail = os.path.split(target)
  if t_head:
    target = os.path.relpath(target, base)
    #print(f'target: {target}')

  os.symlink(target, link_)
