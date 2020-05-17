# Style within notebooks

https://medium.com/@formigone/my-first-custom-theme-for-jupyter-notebook-a9c1e69efdfe

https://stackoverflow.com/questions/32156248/how-do-i-set-custom-css-for-my-ipython-ihaskell-jupyter-notebook

# Inline within code cell

%%html
<style>
h1, .h1, h2, .h2 {font-family: "Trebuchet MS"; color: #2a7bbd;}
</style>

Once executed changes elements.

# Example sheet

https://github.com/barbagroup/AeroPython/blob/master/styles/custom.css
.text_cell_render h6 { /*use this for copyright note*/
    font-family: 'Source Code Pro', sans-serif;
    font-weight: 300;
    font-size: 9pt;
    line-height: 100%;
    color: grey;
    margin-bottom: 1px;
    margin-top: 1px;
}
