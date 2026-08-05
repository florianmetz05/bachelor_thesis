# latexmk only reads .latexmkrc from its current working directory (plus
# system/home) — it does NOT search parent directories. Since every compile
# (VS Code's LaTeX Workshop, or `cd latex_scripts && latexmk foo.tex`) runs
# with this directory as cwd, the config has to live here, not at the project
# root, or it is silently never read and generated files land loose right
# next to the .tex sources.
#
# Paths below are still anchored to the project root (one level up from this
# file, computed via __FILE__) rather than hardcoded relative paths, so the
# destination is identical no matter where latexmk is invoked from.
use File::Basename;
use Cwd 'abs_path';
my $project_root = dirname(dirname(abs_path(__FILE__)));

# Every .tex source lives in latex_scripts/ (this directory) — only one .tex
# per desired PDF. Every generated file goes to one of exactly two places:
#   .build/       - all intermediates (.aux/.log/.toc/.bbl/.out/...),
#                   never touched by hand
#   pdfs/output/  - the final .pdf and .synctex.gz only
$aux_dir = "$project_root/.build";
$out_dir = "$project_root/pdfs/output";

# $emulate_aux: pdflatex on TeX Live has no -aux-directory (that is MiKTeX
# only), so latexmk must emulate it — run the engine with
# -output-directory=$aux_dir and move just the final output to $out_dir
# afterwards. Without setting this explicitly latexmk starts with emulation
# off, lets the engine write .aux/.log/.out/.toc straight into $out_dir, and
# only switches emulation on once it notices, leaving those files stranded
# there.
$emulate_aux = 1;

# $recorder: latexmk hardcodes the .fls path into $out_dir (see $fls_name,
# "%Z%R.fls", in the latexmk source), so it cannot be redirected to $aux_dir by
# configuration. Turning the recorder off suppresses the .fls entirely; latexmk
# then falls back to parsing the .log for dependencies, which is marginally less
# thorough but adequate here.
$recorder = 0;
