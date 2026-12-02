import { Box, LogOut } from "lucide-react";
import { Link, useLocation, useNavigate, useOutletContext } from "react-router";

const Navbar = () => {
  const { isSignedIn, userName, signOut } = useOutletContext<AuthContext>();
  const location = useLocation();
  const navigate = useNavigate();

  const returnTo = `${location.pathname}${location.search}`;
  const authQuery = returnTo === "/" ? "" : `?redirectTo=${encodeURIComponent(returnTo)}`;

  const handleSignOut = async () => {
    await signOut();
    if (location.pathname !== "/") navigate("/");
  };

  return (
    <header className="navbar">
      <nav className="inner">
        <div className="left">
          <Link to="/" className="brand">
            <Box className="logo" aria-hidden="true" />
            <span className="name">Homeify</span>
          </Link>
          <ul className="links">
            <a href="#upload">Floor Plan</a>
            <a href="#projects">Projects</a>
            <a href="#about">About</a>
          </ul>
        </div>
        <div className="actions">
          {isSignedIn ? (
            <>
              <div className="user-chip" title={userName ?? "Your account"}>
                <span className="user-avatar">
                  {(userName ?? "U").trim().charAt(0).toUpperCase() || "U"}
                </span>
                <span className="user-name">{userName}</span>
              </div>
              <button type="button" className="logout" onClick={handleSignOut}>
                <LogOut size={14} aria-hidden="true" />
                <span>Sign out</span>
              </button>
            </>
          ) : (
            <>
              <Link to={`/login${authQuery}`} className="login">
                Log in
              </Link>
              <Link to={`/signup${authQuery}`} className="cta">
                Sign up
              </Link>
            </>
          )}
        </div>
      </nav>
    </header>
  );
};

export default Navbar;
