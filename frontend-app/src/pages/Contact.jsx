import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import styles from '../styles/PageLayout.module.css';
import contactStyles from './Contact.module.css';

const contactDirectory = [
	{
		unit: 'Institute Academic Reception Unit',
		activities: 'General academic enquiries, information dissemination to students and guardians, follow-up on academic matters.',
		staff: ['Shashi Bhushan Jha'],
		phone: '82050',
		email: 'help_ac@iitkgp.ac.in',
	},
	{
		unit: 'Admission & Registration Unit',
		activities: 'Subject registration, fees collection, admission documents, academic calendar, timetable.',
		staff: ['Indira Sharma', 'Yamuna Prasad', 'Goutam Talukdar', 'Wasim Akram'],
		phone: '82077',
		email: 'stu_reg@iitkgp.ac.in',
	},
	{
		unit: 'PG/PhD & Academic Research Unit',
		activities: 'All activities related to PG/PhD/Research programmes including coursework, thesis evaluation, and research progress.',
		staff: ['Vibha Chaubey', 'Sabyasachi Patra', 'Yamuna Prasad', 'Wasim Akram', 'Sujit Majumder'],
		phone: '82076',
		email: 'rs_phd@iitkgp.ac.in',
	},
	{
		unit: 'Examination & Result Unit',
		activities: 'Conducting and scheduling examinations, result compilation, degree certificates, convocation.',
		staff: ['Indira Sharma', 'Shouvik Adhikary', 'Somnath Maiti', 'Piyali Sarkar', 'K. Sudha'],
		phone: '82080',
		email: 'exam@iitkgp.ac.in',
	},
	{
		unit: 'Fellowship & Scholarship Unit',
		activities: 'Processing of fellowships, scholarships, and other expenses including PMRF.',
		staff: ['Indira Sharma', 'K. Sudha', 'Subhra Das', 'Priti Mandal', 'Goutam Talukdar'],
		phone: '82079',
		email: 'fellowship@iitkgp.ac.in',
	},
	{
		unit: 'Academic Meeting & Coordination Unit',
		activities: 'Academic Senate meetings, co-ordination with stakeholders, student disciplinary matters, tendering.',
		staff: ['Shouvik Adhikary', 'Soumadeep Santra'],
		phone: '82071',
		email: 'meeting_acad@iitkgp.ac.in',
	},
];

const whoToContact = [
	{ matter: 'Course registration, timetable, academic calendar', contact: 'Admission & Registration Unit', email: 'stu_reg@iitkgp.ac.in' },
	{ matter: 'PhD/PG research matters, thesis, comprehensive exam', contact: 'PG/PhD & Academic Research Unit', email: 'rs_phd@iitkgp.ac.in' },
	{ matter: 'Examination scheduling, results, grade issues', contact: 'Examination & Result Unit', email: 'exam@iitkgp.ac.in' },
	{ matter: 'Fellowship, PMRF, scholarship processing', contact: 'Fellowship & Scholarship Unit', email: 'fellowship@iitkgp.ac.in' },
	{ matter: 'Degree certificate, transcripts, verification', contact: 'Examination & Result Unit (via ERP)', email: 'exam@iitkgp.ac.in' },
	{ matter: 'NOC, official permissions', contact: 'Academic Section / Respective Department', email: 'help_ac@iitkgp.ac.in' },
	{ matter: 'Senate decisions, academic rule changes', contact: 'Academic Meeting & Coordination Unit', email: 'meeting_acad@iitkgp.ac.in' },
	{ matter: 'Internships and placements', contact: 'Career Development Centre', email: 'cdc@iitkgp.ac.in' },
	{ matter: 'Programme-specific queries (courses, timetable, instructors)', contact: 'Your Department / Academic Unit Office', email: '—' },
	{ matter: 'International exchange, joint degrees', contact: 'Office of International Relations', email: 'ir@iitkgp.ac.in' },
];

export default function Contact() {
	usePageTitle('Contact Us');
	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>Contact Us</span>
						</div>
						<h1 className={styles.pageTitle}>Contact Us</h1>
						<p className={styles.pageSubtitle}>
							Find the right person or unit for your academic query. Please dial +91-3222-2 before any extension number.
						</p>
					</div>
				</div>
			</div>

			<div className="container">

				{/* Whom to contact quick reference */}
				<section className={styles.pageSection} id="whom-to-contact">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Quick Reference</span>
						<h2 className={styles.sectionTitle}>Whom to Contact for Various Matters</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose} style={{ marginBottom: '1.5rem' }}>
						<p>
							For programme-specific academic queries (courses, timetable, instructor issues), contact your
							department or academic unit office first. For institute-level procedures (registration, grades,
							transcripts, degrees), approach the relevant Academic Section unit. For internships and
							placements, contact the Career Development Centre.
						</p>
					</div>
					<table className={styles.infoTable}>
						<thead>
							<tr>
								<th>Matter</th>
								<th>Contact</th>
								<th>Email</th>
							</tr>
						</thead>
						<tbody>
							{whoToContact.map(row => (
								<tr key={row.matter}>
									<td>{row.matter}</td>
									<td><strong>{row.contact}</strong></td>
									<td>
										{row.email !== '—'
											? <a href={`mailto:${row.email}`}>{row.email}</a>
											: '—'}
									</td>
								</tr>
							))}
						</tbody>
					</table>
				</section>

				{/* Full directory */}
				<section className={styles.pageSection} id="academic-section-contacts">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Directory</span>
						<h2 className={styles.sectionTitle}>Academic Section Contacts</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={contactStyles.directoryGrid}>
						{contactDirectory.map(entry => (
							<div key={entry.unit} className={contactStyles.contactCard}>
								<div className={contactStyles.cardHeader}>
									<h3 className={contactStyles.unitName}>{entry.unit}</h3>
								</div>
								<div className={contactStyles.cardBody}>
									<p className={contactStyles.activities}>{entry.activities}</p>
									<div className={contactStyles.staffList}>
										<span className={contactStyles.label}>Staff: </span>
										{entry.staff.join(', ')}
									</div>
									<div className={contactStyles.contactDetails}>
										<a href={`tel:+9132222${entry.phone}`} className={contactStyles.contactLink}>📞 {entry.phone}</a>
										<a href={`mailto:${entry.email}`} className={contactStyles.contactLink}>✉ {entry.email}</a>
									</div>
								</div>
							</div>
						))}
					</div>
				</section>

				{/* Communication directory */}
				<section className={styles.pageSection} id="communication-directory">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Institute Directory</span>
						<h2 className={styles.sectionTitle}>Communication Directory and Institute Contacts</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							For broader contact information covering institute offices, departments, and officials beyond
							the Academic Section, refer to the Communication Directory and KGP Directory available on
							the Students page. These directories help locate phone numbers and emails for administrative
							and academic personnel across the institute.
						</p>
						<p>
							<a href="https://www.iitkgp.ac.in/navpage/student" target="_blank" rel="noreferrer">
								Access the Communication Directory and KGP Directory →
							</a>
						</p>
					</div>
				</section>

				{/* Address */}
				<section className={styles.pageSection} id="location">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Location</span>
						<h2 className={styles.sectionTitle}>Find Us</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={contactStyles.addressBlock}>
						<div className={contactStyles.addressInfo}>
							<p>
								<strong>Academic Section</strong><br />
								Administrative Building, 1st Floor<br />
								IIT Kharagpur, West Bengal — 721302<br />
								India
							</p>
							<div className={contactStyles.contactLinks}>
								<a href="tel:+913222282020">📞 +91-3222-282020</a>
								<a href="mailto:acad@iitkgp.ac.in">✉ acad@iitkgp.ac.in</a>
								<a href="https://www.iitkgp.ac.in" target="_blank" rel="noreferrer">🌐 www.iitkgp.ac.in</a>
								<a href="https://www.iitkgp.ac.in/academic-units" target="_blank" rel="noreferrer">📋 Academic Units Directory</a>
							</div>
						</div>
					</div>
				</section>

			</div>
		</div>
	);
}
