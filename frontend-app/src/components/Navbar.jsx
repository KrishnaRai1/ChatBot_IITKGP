import React from 'react';
import { Link } from 'react-router-dom';

function Navbar({ toggleTheme }) {
    return (
        <header className="navbar">
            <div className="logo-container">
                <div className="logo-icon">A</div>
                <div className="logo-text">
                    <Link to="/" style={{ textDecoration: 'none' }}>
                        <h1>Academic Section</h1>
                        <span>IIT KHARAGPUR</span>
                    </Link>
                </div>
            </div>
            <nav className="nav-links">
                <Link to="/about">About</Link>
                <Link to="/academic-units">Academic Units</Link>
                <Link to="/information">Information</Link>
                <Link to="/programs">Programs</Link>
                <Link to="/documents">Documents</Link>
                <Link to="/news">News</Link>
                <Link to="/faq">FAQ</Link>
            </nav>
            <div className="nav-actions">
                <button onClick={toggleTheme} className="theme-toggle" aria-label="Toggle theme">🌞</button>
                <button className="contact-btn">Contact Us</button>
            </div>
        </header>
    );
}

export default Navbar;
