import React from 'react';
import { Link } from 'react-router-dom';

function Footer() {
    return (
        <footer className="footer">
            <div className="footer-content">
                <div className="footer-left">
                    <h3>Academic Section</h3>
                    <p>Indian Institute of Technology Kharagpur</p>
                    <p>Kharagpur, West Bengal 721302</p>
                </div>
                <div className="footer-links">
                    <h4>Quick Links</h4>
                    <Link to="/about">About Us</Link>
                    <Link to="/contact">Contact Info</Link>
                    <Link to="/privacy">Privacy Policy</Link>
                    <Link to="/terms">Terms of Use</Link>
                </div>
            </div>
            <div className="footer-bottom">
                <p>&copy; {new Date().getFullYear()} IIT Kharagpur. All Rights Reserved.</p>
            </div>
        </footer>
    );
}

export default Footer;
