# Connect Google Classroom (one-time, about 10 minutes, free)

You create a small "app" in your own Google account so Google lets LearnGap read your Classroom with your permission.
LearnGap only asks for **read-only** access. Nothing can be changed or posted.

1. Go to https://console.cloud.google.com and sign in with the Google account you use for Classroom.
   If your university account is blocked here, use a personal Gmail instead: you will not be able to read
   university-only Classroom courses with it, so in that case download your files from Classroom and use the Files tab.
2. Top bar > project picker > **New project**. Name it `LearnGap`. Create.
3. Menu > **APIs & Services > Library**. Search and **Enable** both: *Google Classroom API* and *Google Drive API*.
4. **APIs & Services > OAuth consent screen** (may be called "Google Auth Platform"):
   - User type: **External** (choose **Internal** only if it is offered and your university allows it).
   - App name `LearnGap`, your email for support and contact. Save.
   - Under **Test users** add your own email address. Keep the app in **Testing** mode.
5. **APIs & Services > Credentials > Create credentials > OAuth client ID**. Application type: **Desktop app**. Create.
6. Click **Download JSON**. Rename the file to `credentials.json` and put it in `C:\learngap` (next to `app.py`).
7. Run LearnGap, open **My Courses > Connect Google Classroom > Connect**. In the browser, pick your account.
   Google will say the app is unverified: click **Advanced > Go to LearnGap (unsafe)**. This is your own app, so it is safe.
   Tick the permissions and continue.

Notes
- In Testing mode Google asks you to sign in again about every 7 days. Press Connect again.
- Never share `credentials.json` or the `data\google_token.json` file.
- If you see "access blocked by your organization", your university admin disabled third-party apps. Use the manual download route instead.
