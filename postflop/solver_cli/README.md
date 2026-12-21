# solver_cli (AGPL-3.0)

A small command-line wrapper around [postflop-solver](https://github.com/b-inary/postflop-solver) by b-inary: it reads spot
descriptions as JSON lines on stdin and writes the solved strategies to stdout (see `../run_all.sh`).

Because it links postflop-solver, which is licensed under the GNU Affero General Public License v3.0, this folder is distributed
under the **AGPL-3.0**, not the Apache-2.0 licence of the rest of the repository. The full licence text:
https://www.gnu.org/licenses/agpl-3.0.txt

Build: clone postflop-solver next to this folder as `../postflop-solver`, then `cargo build --release`.
