# Put LearnGap on GitHub (about 5 minutes)

You do this yourself, so your password and tokens never go anywhere else.

1. On github.com click **New repository**. Name it `learngap-ai`. Choose **Private**. Do NOT tick "Add a README".
2. Open a Command Prompt in `C:\learngap` and run these one at a time:

```
git init
git add .
git status
```

3. Read the `git status` list. It must NOT contain: `.env`, `credentials.json`, anything inside `data\`, or any file with `token` in its name. If you see one, stop and tell me.
4. Then:

```
git commit -m "LearnGap AI: first version"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/learngap-ai.git
git push -u origin main
```

GitHub opens a sign-in window the first time. Sign in there.

If `git` is not recognised, install Git for Windows from git-scm.com and open a new Command Prompt.
