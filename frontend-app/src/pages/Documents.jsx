import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import styles from '../styles/PageLayout.module.css';
import docStyles from './Documents.module.css';

const documentCategories = [
	{
		id: 'adm-manuals',
		tag: 'Admission',
		title: 'Admission Manuals',
		icon: '📘',
		note: 'These are the primary manuals for admission at IIT Kharagpur.',
		docs: [
			{ name: 'UG Admission Manual', type: 'PDF', size: '4.5 MB', date: 'Latest', link: 'https://erp.iitkgp.ac.in/UGAdmManual.pdf' },
			{ name: 'PG Admission Manual', type: 'PDF', size: '3.7 MB', date: 'Latest', link: 'https://erp.iitkgp.ac.in/PGAdmManual.pdf' },
			{ name: 'RS Admission Manual', type: 'PDF', size: '2.0 MB', date: 'Latest', link: 'https://erp.iitkgp.ac.in/RSAdmManual.pdf' },
			{ name: 'Preparatory Programme Admission Manual', type: 'PDF', size: '1.6 MB', date: 'Latest', link: 'https://erp.iitkgp.ac.in/Manual_Prep.pdf' }
		],
	},
	{
		id: 'rule-books',
		tag: 'Regulations',
		title: 'Rule Books and Regulations',
		icon: '📘',
		note: 'These are the primary rule books for academic processes at IIT Kharagpur.',
		docs: [
			{ name: 'UG Rules and Regulations (up to Admission Batch 2023)', type: 'PDF', size: '2.0 MB', date: 'Aug 2024', link: '/data/regulation_UG_corrected.pdf' },
			{ name: 'PG Rules and Regulations (2024)', type: 'PDF', size: '84 KB', date: 'Aug 2024', link: '/data/pgdiploma.pdf' },
			{ name: 'PhD Regulations (2023)', type: 'PDF', size: '1.6 MB', date: 'Jan 2023', link: '/data/phdrules_revised.pdf' },
			{ name: 'UG Curricula', type: 'Portal', size: '—', date: 'Jul 2024', link: 'https://erp.iitkgp.ac.in/ERPWebServices/curricula/specialisationList_new_currver2.jsp?stuType=UG' },
			{ name: 'PG Curricula', type: 'Portal', size: '—', date: 'Jul 2024', link: 'https://erp.iitkgp.ac.in/ERPWebServices/curricula/specialisationList_new_curr.jsp?stuType=PG' },
			{ name: 'Academic Calendar 2025-26 (UG)', type: 'PDF', size: '876 KB', date: 'Jul 2025', link: 'data/ACADEMIC_CALENDAR_2025_26_Amendment_2.pdf' },
		],
	},
	{
		id: 'forms',
		tag: 'Forms',
		title: 'Academic Forms and Downloadable Documents',
		icon: '📄',
		note: 'Many academic processes (registration, add/drop, NOC, degree applications) are routed through ERP or through forms referenced by the Academic Section. Please consult the Academic Section or ERP for the latest formats.',
		docs: [
			{ name: 'NOC Request Form', type: 'DOCX', size: '45 KB', date: 'Jan 2024', link: 'data/NOC-Application-form-for-foreign-internship.pdf' },
			{ name: 'Degree Certificate Application (via ERP)', type: 'Portal', size: '—', date: '—', link: 'https://erp.iitkgp.ac.in/' },
			{ name: 'Transcript Request (via ERP)', type: 'Portal', size: '—', date: '—', link: 'https://erp.iitkgp.ac.in/' },
			{ name: 'Degree Verification (via ERP)', type: 'Portal', size: '—', date: '—', link: 'https://erp.iitkgp.ac.in/' },
			{ name: 'Internship Approval Form', type: 'DOCX', size: '55 KB', date: 'Aug 2024', link: 'https://www.iitkgp.ac.in/navpage/student' },
			{ name: 'PMRF Application', type: 'Portal', size: '—', date: '—', link: 'https://pmrf.in' },
			{ name: 'Early Exit Application', type: 'PDF', size: '95 KB', date: 'Jan 2024', link: 'https://www.iitkgp.ac.in/navpage/academics' },
		],
	},
	{
		id: 'best-conference',
		tag: 'Awards',
		title: 'Best Conference Papers',
		icon: '🏆',
		note: 'Best paper awards received by IIT Kharagpur faculty and students at major international conferences.',
		docs: [
			{ name: 'Best Paper — NeurIPS 2024 (Dept. of CSE)', type: 'PDF', size: '2.1 MB', date: 'Dec 2024', link: 'https://www.iitkgp.ac.in/navpage/academics' },
			{ name: 'Best Paper — ICCV 2024 (Dept. of EE)', type: 'PDF', size: '1.8 MB', date: 'Oct 2024', link: 'https://www.iitkgp.ac.in/navpage/academics' },
			{ name: 'Best Paper — ACL 2024 (Dept. of CSE)', type: 'PDF', size: '1.4 MB', date: 'Aug 2024', link: 'https://www.iitkgp.ac.in/navpage/academics' },
		],
	},
];

export default function Documents() {
	usePageTitle('Documents');
	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>Documents</span>
						</div>
						<h1 className={styles.pageTitle}>Documents</h1>
						<p className={styles.pageSubtitle}>
							Official rule books, academic forms, curricula, and award-winning conference papers.
						</p>
					</div>
				</div>
			</div>

			<div className="container">
				{documentCategories.map(cat => (
					<section key={cat.id} className={styles.pageSection} id={cat.id}>
						<div className={styles.sectionHeader}>
							<span className={styles.sectionTag}>{cat.tag}</span>
							<h2 className={styles.sectionTitle}>{cat.icon} {cat.title}</h2>
							<div className={styles.sectionDivider} />
						</div>
						{cat.note && <p className={docStyles.sectionNote}>{cat.note}</p>}
						<div className={docStyles.docList}>
							{cat.docs.map(doc => (
								<div key={doc.name} className={docStyles.docItem}>
									<div className={docStyles.docIcon}>
										{doc.type === 'Portal' ? '🔗' : doc.type === 'DOCX' ? '📝' : '📄'}
									</div>
									<div className={docStyles.docInfo}>
										<div className={docStyles.docName}>{doc.name}</div>
										<div className={docStyles.docMeta}>
											<span className={docStyles.docType}>{doc.type}</span>
											{doc.size !== '—' && <span>{doc.size}</span>}
											{doc.date !== '—' && <span>{doc.date}</span>}
										</div>
									</div>
									<a
										href={doc.link}
										target="_blank"
										rel="noreferrer"
										className={docStyles.downloadBtn}
									>
										{doc.type === 'Portal' ? '↗ Open Portal' : '↓ Download'}
									</a>
								</div>
							))}
						</div>
					</section>
				))}
			</div>
		</div>
	);
}
