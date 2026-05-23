import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import styles from '../styles/PageLayout.module.css';

const programs = [
	{
		id: 'undergraduate',
		tag: 'UG Programmes',
		title: 'Undergraduate Programs',
		desc: 'Undergraduate programs at IIT Kharagpur mainly consist of BTech, BArch, BSc, and dual-degree programs offered by engineering, architecture, science, and interdisciplinary units. UG curricula are published under the Academics section, specifying semester-wise course structure, credit distribution, and elective options for each program.',
		bullets: [
			'4-year B.Tech programme across 20+ disciplines',
			'5-year B.Arch programme',
			'5-year Dual Degree (B.Tech + M.Tech)',
			'B.Sc and integrated M.Sc programmes in Sciences',
			'Admission via JEE Advanced',
		],
		link: 'https://www.iitkgp.ac.in/navpage/academics',
	},
	{
		id: 'postgraduate',
		tag: 'PG Programmes',
		title: 'Postgraduate Programs',
		desc: 'Postgraduate programs include MTech, MSc, MBA, MHRM, LLM/LLB-related courses through the law school, and other master\'s degrees across engineering, science, management, law, and interdisciplinary areas. Detailed PG Curricula specify program structure and are accessible via the Academics page.',
		bullets: [
			'M.Tech (2 years) — GATE score required for most programmes',
			'M.Sc (2 years) — admission via JAM',
			'MBA and MHRM — via CAT/GATE',
			'LLM and LLB-related programmes (Rajiv Gandhi School of Intellectual Property Law)',
			'M.Des and M.Arch programmes',
		],
		link: 'https://www.iitkgp.ac.in/navpage/academics',
	},
	{
		id: 'research',
		tag: 'Research',
		title: 'Research (PhD) Programs',
		desc: 'Research programs span all major departments and centres and lead to PhD degrees. Requirements on coursework, comprehensive examinations, research progress, and thesis submission are defined in the academic rules. Many research scholars are associated with centres under Dean R&D, enabling collaborative and sponsored research.',
		bullets: [
			'Full-time PhD in all departments and centres',
			'Part-time PhD for industry professionals',
			'Specific coursework and comprehensive examination requirements',
			'PMRF, institute fellowships, and project assistantships available',
			'Collaborative and sponsored research through Dean R&D centres',
		],
		link: 'https://www.iitkgp.ac.in/navpage/academics',
	},
	{
		id: 'postdoc',
		tag: 'Post-Doctoral',
		title: 'Postdoctoral Programs',
		desc: 'Postdoctoral opportunities are offered through departments and research centres, often aligned with funded projects or institute fellowships. They are coordinated through research and academic offices rather than standard curricula pages. Expectations primarily focus on research output, publications, and contribution to ongoing academic and research activities.',
		bullets: [
			'Project-based postdoctoral appointments across departments',
			'National Postdoctoral Fellowship (NPDF)',
			'Collaborative international postdoc positions',
			'Coordinated through research and academic offices',
			'Duration typically 1–3 years',
		],
		link: 'https://www.iitkgp.ac.in/navpage/academics',
	},
	{
		id: 'international',
		tag: 'Global',
		title: 'International Programs and Relations',
		desc: 'Academic internationalization is handled via the International Relations office, facilitating exchange programs, joint degrees, and incoming/outgoing student mobility. Details on partner universities, exchange schemes, and international student support are linked from the Academics section.',
		bullets: [
			'Student exchange and semester abroad programmes',
			'Joint degree programmes with global partner universities',
			'Incoming international student admissions at all levels',
			'ICCR and SAARC scholarship pathways',
			'Coordinated through the Office of International Relations',
		],
		link: 'https://www.iitkgp.ac.in/navpage/academics',
	},
	{
		id: 'industry-specific',
		tag: 'Industry',
		title: 'Industry-Specific Programs',
		desc: 'Several centres and schools — including Advanced Manufacturing, Petroleum Engineering, Infrastructure Design and Management, and management and entrepreneurship schools — run programs and tailored curricula oriented towards industry needs. Short-term certificate programs, specialized MTechs, and executive education are associated with these units.',
		bullets: [
			'Industry-sponsored M.Tech programmes',
			'Executive education and short-term certificate courses',
			'Technology Innovation & Entrepreneurship Hub programmes',
			'Collaborative research with industry partners',
			'Detailed through individual department and centre pages',
		],
		link: 'https://www.iitkgp.ac.in/navpage/academics',
	},
];

export default function Programs() {
	usePageTitle('Programs');
	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>Programs</span>
						</div>
						<h1 className={styles.pageTitle}>Academic Programs</h1>
						<p className={styles.pageSubtitle}>
							Explore the full spectrum of academic programmes offered at IIT Kharagpur.
						</p>
					</div>
				</div>
			</div>

			<div className="container">
				{programs.map(prog => (
					<section key={prog.id} className={styles.pageSection} id={prog.id}>
						<div className={styles.sectionHeader}>
							<span className={styles.sectionTag}>{prog.tag}</span>
							<h2 className={styles.sectionTitle}>{prog.title}</h2>
							<div className={styles.sectionDivider} />
						</div>
						<div className={styles.prose}>
							<p>{prog.desc}</p>
							<ul>
								{prog.bullets.map(b => <li key={b}>{b}</li>)}
							</ul>
							<p style={{ marginTop: '1rem' }}>
								<a href={prog.link} target="_blank" rel="noreferrer">
									View full curriculum details on the Institute Academics page →
								</a>
							</p>
						</div>
					</section>
				))}
			</div>
		</div>
	);
}
