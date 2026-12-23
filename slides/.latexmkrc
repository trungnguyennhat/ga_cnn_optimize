# HUST Beamer Theme - latexmk configuration for slides/ (LuaLaTeX)
ensure_path(
    'TEXINPUTS',
    '.',
    './source//',
    '../source//',
    'D:/Downloads/slide-ga',
    'D:/Downloads/slide-ga/source//',
    'D:/Downloads/slide-ga/assets//'
);
$pdf_mode = 4;
$lualatex = 'lualatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
# Redirect -pdf (default VS Code LaTeX Workshop latexmk flag) to lualatex for HUST theme
$pdflatex = $lualatex;
$biber = 'biber %O %S';
$bibtex_use = 2;
$out_dir = '.';
$clean_ext = 'nav snm vrb bbl run.xml bcf xdv';
