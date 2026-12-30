# Git Cheat Sheet

A short list of the commands I use every day, with a sentence on what each one does.

## Starting out

```bash
git init                 # turn the current folder into a repository
git clone <url>          # copy a repository from a server
git status               # what changed since the last commit?
```

## Saving work

```bash
git add notes.md         # stage one file
git add .                # stage everything in this folder
git commit -m "Add notes on bread"
```

A commit is a snapshot of the staged files. Write the message as if you were finishing the
sentence "This commit will ...", for example "Fix typo in the README".

## Branches

```bash
git switch -c feature/search   # create a branch and move to it
git switch main                # go back to main
git merge feature/search       # bring the branch's commits into main
git branch -d feature/search   # delete the branch once it is merged
```

Branches are cheap. Make one for every experiment, and delete it when you are done.

## Looking back

```bash
git log --oneline --graph      # compact history
git diff                       # unstaged changes
git diff --staged              # staged changes
git show HEAD~1                # the commit before the latest one
```

## Undoing things

- `git restore notes.md` throws away unstaged changes to a file.
- `git restore --staged notes.md` unstages a file but keeps the changes.
- `git revert <commit>` makes a new commit that undoes an old one. It is safe on shared branches.
- `git reset --hard` deletes uncommitted work for good. Use it only when you are sure.

## Working with a server

```bash
git remote -v                  # list servers
git pull                       # fetch and merge new commits
git push -u origin main        # upload main and remember the server
```

## A config worth having

```ini
[user]
    name = Your Name
    email = you@example.com
[pull]
    rebase = true
[init]
    defaultBranch = main
```

When something goes wrong, `git status` almost always tells you what to do next. Read it slowly
before typing anything else.
