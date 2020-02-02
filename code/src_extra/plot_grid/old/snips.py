
# creating html
with open(os.path.join(outdir, 'include.html'), 'a') as out:
      out.write(f'<p>{svg_name} <img src="{svg_name}" width="200"></p>\n')
