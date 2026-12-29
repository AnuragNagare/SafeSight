import { createContext, useContext, useEffect, useState } from "react";
import { HashRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api, getToken, setToken, User } from "./api";
import Login from "./pages/Login";
import Events from "./pages/Events";
import EventDetail from "./pages/EventDetail";
import Cameras from "./pages/Cameras";
import CameraPage from "./pages/CameraPage";
import StatsPage from "./pages/Stats";
import Alerts from "./pages/Alerts";

interface AuthCtx { user: User; logout: () => void }
const Auth = createContext<AuthCtx | null>(null);
export const useAuth = () => useContext(Auth)!;

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(!!getToken());

  useEffect(() => {
    if (getToken()) api.me().then(setUser).catch(() => setToken(null)).finally(() => setChecking(false));
    const onLogout = () => setUser(null);
    window.addEventListener("safesight:logout", onLogout);
    return () => window.removeEventListener("safesight:logout", onLogout);
  }, []);

  if (checking) return <div className="center muted">Loading...</div>;
  if (!user) return <Login onLogin={(token, u) => { setToken(token); setUser(u); }} />;
  const logout = () => { setToken(null); setUser(null); };

  return (
    <Auth.Provider value={{ user, logout }}>
      <HashRouter>
        <div className="shell">
          <nav className="side">
            <div className="brand"><span className="logo" aria-hidden />SafeSight</div>
            <NavLink to="/events">Events</NavLink>
            <NavLink to="/cameras">Cameras</NavLink>
            <NavLink to="/stats">Statistics</NavLink>
            <NavLink to="/alerts">Alerts sent</NavLink>
            <div className="side-foot">
              <div className="who">{user.name || user.email}<span>{user.role}</span></div>
              <button className="link" onClick={logout}>Sign out</button>
            </div>
          </nav>
          <main className="main">
            <Routes>
              <Route path="/events" element={<Events />} />
              <Route path="/events/:id" element={<EventDetail />} />
              <Route path="/cameras" element={<Cameras />} />
              <Route path="/cameras/:site/:cam" element={<CameraPage />} />
              <Route path="/stats" element={<StatsPage />} />
              <Route path="/alerts" element={<Alerts />} />
              <Route path="*" element={<Navigate to="/events" replace />} />
            </Routes>
          </main>
        </div>
      </HashRouter>
    </Auth.Provider>
  );
}
