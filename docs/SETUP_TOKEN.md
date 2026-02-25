# How to Set Up Your API Token

You have **three options** to set your ENTSO-E API token. Choose the one that works best for you:

## Option 1: Using .env File (Recommended - Easiest)

1. Create a file named `.env` in the project directory:
   ```bash
   cd /Users/rinku/Library/Mobile\ Documents/com~apple~CloudDocs/Work/Fun_project
   ```

2. Add your token to the `.env` file:
   ```bash
   echo 'ENTSOE_API_TOKEN="your_token"' > .env
   ```
   
   Or manually create `.env` with this content:
   ```
   ENTSOE_API_TOKEN="8dab92a8-263c-45b3-954f-59374d91beda"
   ```

3. The script will automatically load it! No need to export anything.

**Note**: The `.env` file is already in `.gitignore`, so your token won't be committed to git.

---

## Option 2: Permanent Shell Configuration (For Terminal Sessions)

Add the token to your shell configuration file so it's available in every terminal session:

1. Open your `.zshrc` file:
   ```bash
   nano ~/.zshrc
   ```
   (or use `vim ~/.zshrc` or any text editor)

2. Add this line at the end of the file:
   ```bash
   export ENTSOE_API_TOKEN="8dab92a8-263c-45b3-954f-59374d91beda"
   ```

3. Save and close the file (in nano: Ctrl+X, then Y, then Enter)

4. Reload your shell configuration:
   ```bash
   source ~/.zshrc
   ```

Now the token will be available in all new terminal sessions!

---

## Option 3: Temporary (Current Session Only)

If you only need it for the current terminal session, use:
```bash
export ENTSOE_API_TOKEN="8dab92a8-263c-45b3-954f-59374d91beda"
```

**Note**: This only works until you close the terminal window.

---

## Verify Your Token is Set

You can verify your token is accessible by running:
```bash
echo $ENTSOE_API_TOKEN
```

If it shows your token, you're all set!

---

## Which Option Should You Choose?

- **Option 1 (.env file)**: Best for project-specific tokens, easy to manage
- **Option 2 (.zshrc)**: Best if you want the token available globally in all terminal sessions
- **Option 3 (export)**: Quick and temporary, good for testing

**Recommendation**: Use Option 1 (.env file) - it's the simplest and keeps your token with the project!
