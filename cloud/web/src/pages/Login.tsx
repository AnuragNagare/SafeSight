import { FormEvent, useState } from "react";
import { api, User } from "../api";

export default function Login({ onLogin }: { onLogin: (token: string, u: User) => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true); setError("");
    try { const r = await api.login(email, password); onLogin(r.token, r.user); }
    catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  return (
    <div className="login">
      <form onSubmit={submit} className="login-card">
        <div className="brand dark"><span className="logo" aria-hidden />SafeSight</div>
        <p className="muted">Workplace safety alerts</p>
        <label>Email<input type="email" value={email} onChange={(e) => setEmail(e.target.value)} autoFocus required /></label>
        <label>Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <div className="error">{error}</div>}
        <button className="primary" disabled={busy}>{busy ? "Signing in..." : "Sign in"}</button>
      </form>
    </div>
  );
}
