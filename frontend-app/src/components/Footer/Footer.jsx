import { Link } from 'react-router-dom';
import styles from './Footer.module.css';

export default function Footer() {
	return (
		<footer className={styles.footer}>
			<div className="container">
				<div className={styles.footerTop}>
					<div className={styles.footerBrand}>
						<div className={styles.brandRow}>
							<div className={styles.brandIcon}>A</div>
							<div>
								<div className={styles.brandName}>Academic Section</div>
								<div className={styles.brandSub}>IIT Kharagpur</div>
							</div>
						</div>
						<p className={styles.footerDesc}>
							The Academic Section manages all academic affairs of IIT Kharagpur,
							supporting students, faculty, and administration in their academic journey.
						</p>
						<div className={styles.footerContact}>
							<span>📍 IIT Kharagpur, West Bengal — 721302</span>
							<span>📞 +91-3222-282020</span>
							<a href="mailto:acad@iitkgp.ac.in">✉ acad@iitkgp.ac.in</a>
						</div>
					</div>

					<div className={styles.footerCol}>
						<h4>Quick Links</h4>
						<ul>
							<li><Link to="/about">About Us</Link></li>
							<li><Link to="/academic-units">Academic Units</Link></li>
							<li><Link to="/programs">Programs</Link></li>
							<li><Link to="/information">Information</Link></li>
							<li><Link to="/news">News</Link></li>
							<li><Link to="/faq">FAQ</Link></li>
						</ul>
					</div>

					<div className={styles.footerCol}>
						<h4>Programs</h4>
						<ul>
							<li><Link to="/programs#undergraduate">Undergraduate</Link></li>
							<li><Link to="/programs#postgraduate">Postgraduate</Link></li>
							<li><Link to="/programs#research">Research</Link></li>
							<li><Link to="/programs#postdoc">Postdoc</Link></li>
							<li><Link to="/programs#international">International</Link></li>
						</ul>
					</div>

					<div className={styles.footerCol}>
						<h4>Resources</h4>
						<ul>
							<li><Link to="/documents">Documents</Link></li>
							<li><Link to="/information#academic-rules">Academic Rules</Link></li>
							<li><Link to="/information#fellowship">Fellowship</Link></li>
							<li><Link to="/contact">Contact Us</Link></li>
							<li><a href="https://www.iitkgp.ac.in" target="_blank" rel="noreferrer">Main Website</a></li>
						</ul>
					</div>
				</div>

				<div className={styles.footerBottom}>
					<span>© {new Date().getFullYear()} Academic Section, IIT Kharagpur. All rights reserved.</span>
					<ul className={styles.footerBottomLinks}>
						<li><a href="#">Privacy Policy</a></li>
						<li><a href="#">Terms of Use</a></li>
						<li><a href="#">Accessibility</a></li>
					</ul>
				</div>
			</div>
		</footer>
	);
}
