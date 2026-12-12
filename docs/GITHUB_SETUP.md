# Upload this repository to GitHub

Suggested name: **aoi-unreliable-parallel-servers**.

Suggested description:

> Exact analysis and event-driven simulations of average and peak age of information in a common-buffer M/M/c system with independently failing and repairable parallel servers.

## Option A: Upload through the GitHub website

This option does not require installing Git.

1. Download and extract the supplied repository ZIP. Open the extracted `aoi-unreliable-parallel-servers` folder. You should see `README.md`, the Python files, `aoi_simulator.cpp`, and the `data`, `docs`, `figures`, `tests`, and `verification` folders.
2. Sign in at [github.com](https://github.com), then open [github.com/new](https://github.com/new).
3. Select your account as the owner. Enter the repository name above and the suggested description, or use your own description.
4. Choose **Public** if you want everyone to access the code. The package already supplies a README and `.gitignore`, so leave GitHub's options to generate those files unchecked. A software license has not been selected; you can add the license chosen for your project separately.
5. Click **Create repository**.
6. On the empty repository page, choose **uploading an existing file**. If the repository already has files, choose **Add file > Upload files**.
7. Drag the **contents** of the extracted folder into the upload area. Include the folders and the `.gitignore` and `.gitattributes` files. Upload the extracted source files, rather than only the ZIP. Check that `README.md` will appear at the top level, without an extra containing folder.
8. Enter the commit message **Add AoI simulation and reproducibility code**. Commit the upload. If GitHub offers a new branch and **Propose changes**, create the pull request and merge it into the default branch.
9. Open the repository's main page. Check that the README is rendered, the two figure previews load, and the Python, C++ and JSON files can be opened.
10. Share the repository URL, which will have the form `https://github.com/YOUR-USERNAME/aoi-unreliable-parallel-servers`.

The generated local `build/`, `outputs/` and `.venv/` folders are excluded from the delivery ZIP. Source files, reference JSON and the reproduced previews are included. The package is smaller than GitHub's browser upload limits.

## Option B: Upload using Git

Use this option for easier future updates. First install Git and create an **empty** repository using steps 2-5 above. For this method, do not initialize the remote repository with a README, `.gitignore` or license, because those would create a separate initial commit.

Open Git Bash, PowerShell or a terminal inside the extracted repository folder and run:

```bash
git init -b main
git add .
git status
git commit -m "Add AoI simulation and reproducibility code"
git remote add origin https://github.com/YOUR-USERNAME/aoi-unreliable-parallel-servers.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your actual GitHub username. Complete GitHub's authentication prompt when required.

If Git asks for your commit identity, configure your name and a GitHub-verified email address, then repeat the commit and push:

```bash
git config --global user.name "Aresh Dadlani"
git config --global user.email "YOUR-VERIFIED-GITHUB-EMAIL"
```

For later updates:

```bash
git add .
git commit -m "Describe the change"
git push
```

The supplied `.gitignore` keeps rebuilt binaries, virtual environments and local experiment outputs out of commits. Reference results under `data/` and the release verification under `verification/` are included intentionally.

## Check a fresh download

Once uploaded, clone or download your repository into a different folder and follow the README's installation instructions. The basic commands are:

```bash
python -m pip install -r requirements.txt
python generate_fig2.py
python generate_fig3.py
python -m unittest discover -s tests -p "test_*.py" -v
python validate.py
```

Only fresh MC simulations require a C++ compiler. Saved-result figure generation, the mathematical benchmarks, and default data validation need only the Python dependencies.

## Optional finishing steps

- Add the software license selected for the project.
- Update the citation metadata with the paper's final publication details when available.
- Create a tagged release, such as `v1.0.0`, for the exact version used with the paper.
- Add the repository URL to the paper's reproducibility statement.

## Official GitHub instructions

- [Create a new repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)
- [Upload existing files](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
- [Push a local project using Git](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
