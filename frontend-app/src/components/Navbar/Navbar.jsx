import { useState } from 'react';
import { NavLink } from 'react-router-dom';
//import { useThemeContext } from '../../context/ThemeContext';
import styles from './Navbar.module.css';

const navItems = [
	{ label: 'About', path: '/about' },
	{ label: 'Academic Units', path: '/academic-units' },
	{ label: 'Information', path: '/information' },
	{ label: 'Programs', path: '/programs' },
	{ label: 'Documents', path: '/documents' },
	{ label: 'News', path: '/news' },
	{ label: 'FAQ', path: '/faq' },
];

export default function Navbar({ toggleTheme, theme }) {
	const [menuOpen, setMenuOpen] = useState(false);
	//const { e, toggle } = useThemeContext();

	return (
		<header className={styles.navbar}>
			<div className={styles.topBar}>
				<div className={`container ${styles.topBarInner}`}>
					<span>Academic Section, IIT Kharagpur</span>
					<ul className={styles.topBarLinks}>
						<li><a href="https://www.iitkgp.ac.in" target="_blank" rel="noreferrer">Main Institute Site</a></li>
						<li><a href="mailto:acad@iitkgp.ac.in">acad@iitkgp.ac.in</a></li>
					</ul>
				</div>
			</div>

			<div className="container">
				<nav className={styles.mainNav}>
					<NavLink to="/" className={styles.brand}>
						<div className={styles.brandIcon}>A</div>
						<div className={styles.brandText}>
							<span className={styles.brandName}>Academic Section</span>
							<span className={styles.brandSub}>IIT Kharagpur</span>
						</div>
					</NavLink>

					<button
						className={styles.hamburger}
						onClick={() => setMenuOpen(o => !o)}
						aria-label="Toggle menu"
					>
						<span /><span /><span />
					</button>

					<ul className={`${styles.navLinks} ${menuOpen ? styles.open : ''}`}>
						{navItems.map(({ label, path }) => (
							<li key={path} className={styles.navItem}>
								<NavLink
									to={path}
									className={({ isActive }) =>
										`${styles.navLink} ${isActive ? styles.active : ''}`
									}
									onClick={() => setMenuOpen(false)}
								>
									{label}
								</NavLink>
							</li>
						))}
						<li className={styles.navItem}>
							<button
								className={styles.themeToggle}
								onClick={toggleTheme}
								aria-label="Toggle dark mode"
								title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
							>
								{theme === 'dark' ? '☀️' : '🌙'}
							</button>
						</li>
						<li>
							<NavLink
								to="/contact"
								className={({ isActive }) =>
									`${styles.navLink} ${styles.contactLink} ${isActive ? styles.active : ''}`
								}
								onClick={() => setMenuOpen(false)}
							>
								Contact Us
							</NavLink>
						</li>
					</ul>
				</nav>
			</div>
			<div className={styles.accentBar} />
		</header>
	);
}

