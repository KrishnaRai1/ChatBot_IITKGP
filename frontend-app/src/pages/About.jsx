import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import styles from '../styles/PageLayout.module.css';

const adminTeam = [
	{ name: 'Dean of Academic Affairs', role: 'Overall oversight of academic operations, Senate decisions, and academic policy.', email: 'dean_acad@iitkgp.ac.in', phone: '82001' },
	{ name: 'Associate Dean (Academic)', role: 'UG/PG academic coordination, curriculum oversight, and academic rule implementation.', email: 'assodean_acad@iitkgp.ac.in', phone: '82002' },
	{ name: 'Associate Dean (Postgraduate)', role: 'Postgraduate program administration, PG registration, and PG rule enforcement.', email: 'assodean_pg@iitkgp.ac.in', phone: '82003' },
	{ name: 'Associate Dean (Research)', role: 'PhD program oversight, research scholar matters, and thesis-related processes.', email: 'assodean_res@iitkgp.ac.in', phone: '82004' },
	{ name: 'Associate Dean (International Relations)', role: 'Exchange programs, international student support, and global academic partnerships.', email: 'assodean_ir@iitkgp.ac.in', phone: '82005' },
	{ name: 'Deputy Registrar (Academic)', role: 'Administrative head of the Academic Section; coordinates staff and processes.', email: 'dracad@iitkgp.ac.in', phone: '82075' },
];

const staffUnits = [
	{ icon: '📋', name: 'Admission & Registration Unit', desc: 'Handles subject registration, fee collection, admission documents, academic calendar, and timetable coordination.' },
	{ icon: '🎓', name: 'PG/PhD & Academic Research Unit', desc: 'Manages all PG and PhD academic processes including coursework registration, thesis evaluation, and research progress tracking.' },
	{ icon: '📝', name: 'Examination & Result Unit', desc: 'Conducts and schedules examinations, compiles results, processes degree certificates, and manages convocation.' },
	{ icon: '💰', name: 'Fellowship & Scholarship Unit', desc: 'Processes fellowships, scholarships, PMRF, and other financial support for research and PG students.' },
	{ icon: '🤝', name: 'Academic Meeting & Coordination Unit', desc: 'Coordinates Academic Senate meetings, student disciplinary matters, and administrative tendering.' },
	{ icon: '🏫', name: 'Department/School/Centre Offices', desc: 'Each Academic Unit has its own office staff managing local academic records, timetables, and communication with students and the central Academic Section.' },
];

export default function About() {
	usePageTitle('About Us');
	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>About</span>
						</div>
						<h1 className={styles.pageTitle}>About Us</h1>
						<p className={styles.pageSubtitle}>
							The Academic Section — the administrative heart of IIT Kharagpur's academic operations.
						</p>
					</div>
				</div>
			</div>

			<div className="container">

				<section className={styles.pageSection} id="about-us">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Overview</span>
						<h2 className={styles.sectionTitle}>About the Academic Section</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							IIT Kharagpur is a national institute of higher education and research offering undergraduate,
							postgraduate, and doctoral programs across engineering, sciences, management, law, architecture,
							humanities, and interdisciplinary areas. Its academics are organized into faculties, departments,
							schools, and centres — collectively called Academic Units — which design curricula, conduct
							teaching, and drive research.
						</p>
						<p>
							Academic matters are overseen by the central Academic Section under the Deans and Associate
							Deans (Academic, Postgraduate, Research, and International Relations). The Academic Section
							coordinates registration, examinations, results, degrees, and academic rules, and interfaces
							with departments and students to implement Senate-approved regulations and academic decisions.
						</p>
						<p>
							The Academic Section is supported by officers and staff who handle programme-wise processes
							such as registration, grade processing, thesis evaluation, degree issue, and related
							certificates. Academic Units have their own office staff who manage local academic records,
							timetables, and communication with students and the central Academic Section.
						</p>
					</div>
				</section>

				<section className={styles.pageSection} id="administration">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Leadership</span>
						<h2 className={styles.sectionTitle}>Administration</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose} style={{ marginBottom: '1.5rem' }}>
						<p>
							Academic administration at IIT Kharagpur is led by the Dean of Academic Affairs and supported
							by Associate Deans covering different portfolios. The Deputy Registrar (Academic) heads the
							administrative staff of the Academic Section.
						</p>
					</div>
					<table className={styles.infoTable}>
						<thead>
							<tr>
								<th>Position</th>
								<th>Responsibilities</th>
								<th>Email</th>
								<th>Ext.</th>
							</tr>
						</thead>
						<tbody>
							{adminTeam.map(person => (
								<tr key={person.email}>
									<td><strong>{person.name}</strong></td>
									<td>{person.role}</td>
									<td><a href={`mailto:${person.email}`}>{person.email}</a></td>
									<td>{person.phone}</td>
								</tr>
							))}
						</tbody>
					</table>
				</section>

				<section className={styles.pageSection} id="staffs">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Units & Staff</span>
						<h2 className={styles.sectionTitle}>Staffs</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose} style={{ marginBottom: '1.5rem' }}>
						<p>
							The Academic Section is organized into functional units, each staffed by officers responsible
							for specific academic processes. For detailed staff listings and contact information, visit the{' '}
							<Link to="/contact">Contact Us</Link> page.
						</p>
					</div>
					<div className={styles.cardGrid}>
						{staffUnits.map(unit => (
							<div key={unit.name} className={styles.card}>
								<div className={styles.cardIcon}>{unit.icon}</div>
								<div className={styles.cardTitle}>{unit.name}</div>
								<p className={styles.cardDesc}>{unit.desc}</p>
							</div>
						))}
					</div>
				</section>

				<section className={styles.pageSection} id="rules">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Governance</span>
						<h2 className={styles.sectionTitle}>Academic Rules</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							Academic rules and regulations define curricula structure, credit requirements, performance
							criteria, progression rules, and graduation conditions for different programs (UG, PG, PhD, etc.).
							These rules are maintained centrally and are periodically updated for new admission batches.
						</p>
						<p>
							The rules cover topics such as programme structure, registration norms, add/drop rules,
							performance indices, backlogs, probation, change of programme, withdrawal, and graduation
							requirements. Detailed rule books are available on the{' '}
							<Link to="/documents">Documents</Link> page and also linked from the{' '}
							<a href="https://www.iitkgp.ac.in/navpage/academics" target="_blank" rel="noreferrer">Institute Academics page</a>.
						</p>
						<ul>
							<li>UG Rules and Regulations (for admission batches up to 2023) are available as official documents.</li>
							<li>PG and PhD rules are defined separately and updated periodically.</li>
							<li>All rules are approved by the Academic Senate before implementation.</li>
						</ul>
					</div>
				</section>

				<section className={styles.pageSection} id="early-exit-rules">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Policy</span>
						<h2 className={styles.sectionTitle}>Early Exit Rules</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							Early-exit provisions — such as exit with a lower degree or certificate before completing the
							originally registered programme — are covered under programme-specific rules in the academic
							regulations for UG or integrated programs where applicable.
						</p>
						<p>
							Conditions typically involve earning a specified minimum number of credits and satisfying
							defined performance thresholds. These are detailed in the respective rule documents rather
							than on the top-level Academics page. Students should refer to the applicable rule book on
							the <Link to="/documents">Documents</Link> page for precise conditions.
						</p>
					</div>
				</section>

			</div>
		</div>
	);
}
