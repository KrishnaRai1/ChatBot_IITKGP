import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import styles from '../styles/PageLayout.module.css';

const faculties = [
	{
		id: 'foe-a',
		tag: 'Engineering & Architecture',
		title: 'Faculty of Engineering and Architecture (FoE&A)',
		desc: 'Covers core engineering and architecture disciplines. Runs major BTech, MTech, dual-degree, and PhD programs. Includes specialised centres such as Steel Technology Centre, Subir Chowdhury School of Quality and Reliability, Rubber Technology, and Infrastructure Design and Management.',
		units: [
			'Aerospace Engineering',
			'Agricultural and Food Engineering',
			'Architecture and Regional Planning',
			'Artificial Intelligence',
			'Chemical Engineering',
			'Civil Engineering',
			'Computer Science and Engineering',
			'Electrical Engineering',
			'Electronics and Electrical Communication Engineering',
			'Mechanical Engineering',
			'Metallurgical and Materials Engineering',
			'Mining Engineering',
			'Ocean Engineering and Naval Architecture',
			'Industrial and Systems Engineering',
		],
	},
	{
		id: 'fos',
		tag: 'Sciences',
		title: 'Faculty of Sciences (FoS)',
		desc: 'Includes Chemistry, Mathematics, Physics, Geology and Geophysics, and interdisciplinary centres like the Centre for Ocean, River, Atmosphere and Land Sciences (CORAL). Offers BSc, integrated, MSc, and PhD programs and supports science teaching across all engineering degrees.',
		units: [
			'Chemistry',
			'Mathematics',
			'Physics',
			'Geology and Geophysics',
			'Centre for Ocean, River, Atmosphere and Land Sciences (CORAL)',
		],
	},
	{
		id: 'fobb',
		tag: 'Biosciences & Biotechnology',
		title: 'Faculty of Biosciences and Biotechnology',
		desc: 'Offers biosciences, biotechnology, medical technology, and bioenergy-related programs at PG and PhD levels. Participates in interdisciplinary health and life-science projects.',
		units: [
			'Department of Bioscience and Biotechnology',
			'Centre of Excellence in Affordable Healthcare',
			'P.K. Sinha Centre for Bioenergy and Renewables',
			'School of Medical Science and Technology',
		],
	},
	{
		id: 'fis',
		tag: 'Interdisciplinary',
		title: 'Faculty of Interdisciplinary Studies',
		desc: 'Hosts interdisciplinary centres and schools spanning arts, policy, sustainability, technology, and social sciences. Also includes the Rajiv Gandhi School of Intellectual Property Law and Vinod Gupta School of Management.',
		units: [
			'Academy of Classical and Folk Arts',
			'Advanced Technology Development Centre',
			'Centre for Computational and Data Sciences',
			'Rural Development and Innovative Sustainable Technology',
			'Centre for Sustainable and Community Development',
			'Indian Knowledge Systems',
			'Centre for Sustainable Development',
			'Petroleum Engineering',
			'Centre for Education',
			'Energy Science and Engineering',
			'Environmental Science and Engineering',
			'Humanities and Social Sciences',
			'Materials Science Centre',
			'Nano Science and Technology',
			'Schools for Leadership and Entrepreneurship',
			'Happiness Science',
			'Water Resources',
			'Rajiv Gandhi School of Intellectual Property Law',
			'Vinod Gupta School of Management',
		],
	},
	{
		id: 'research-centres',
		tag: 'Research & Innovation',
		title: 'Research and Innovation Centres (under Dean R&D)',
		desc: 'These units primarily support sponsored research, advanced facilities, and collaborative projects. They are closely connected to academic programs but focus on research output rather than standard degree administration.',
		units: [
			'Centre for Railway Research',
			'Centre of Excellence in Advanced Manufacturing Technology',
			'Centre for Advanced Transportation',
			'DRDO Industry Academia Centre of Excellence',
			'Kalpana Chawla Space Technology Cell',
			'M. N. Faruqi Centre for Innovation',
			'Manekshaw Center for National Security Studies and Research',
			'Dr B C Roy Multi Speciality Medical Research Centre',
		],
	},
];

export default function AcademicUnits() {
	usePageTitle('Academic Units');
	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>Academic Units</span>
						</div>
						<h1 className={styles.pageTitle}>Academic Units</h1>
						<p className={styles.pageSubtitle}>
							IIT Kharagpur's academic units span faculties, departments, schools, and research centres — each designing curricula, conducting teaching, and driving research.
						</p>
					</div>
				</div>
			</div>

			<div className="container">
				{/* Overview */}
				<section className={styles.pageSection} id="overview">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Overview</span>
						<h2 className={styles.sectionTitle}>Structure of Academic Units</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							Academic Units at IIT Kharagpur are grouped into four faculties and a set of Research and Innovation Centres under the Dean of Research & Development. Each unit offers specific academic programs, hosts faculty, and maintains laboratories and research groups.
						</p>
						<p>
							The faculties are: the Faculty of Engineering and Architecture, the Faculty of Sciences, the Faculty of Biosciences and Biotechnology, and the Faculty of Interdisciplinary Studies. These units design curricula, conduct teaching, and coordinate with the central Academic Section on all academic matters.
						</p>
					</div>
				</section>

				{faculties.map(faculty => (
					<section key={faculty.id} className={styles.pageSection} id={faculty.id}>
						<div className={styles.sectionHeader}>
							<span className={styles.sectionTag}>{faculty.tag}</span>
							<h2 className={styles.sectionTitle}>{faculty.title}</h2>
							<div className={styles.sectionDivider} />
						</div>
						<div className={styles.prose}>
							<p>{faculty.desc}</p>
						</div>
						<div className={styles.cardGrid} style={{ marginTop: '1.5rem' }}>
							{faculty.units.map(unit => (
								<div key={unit} className={styles.card}>
									<div className={styles.cardTitle}>{unit}</div>
								</div>
							))}
						</div>
					</section>
				))}
			</div>
		</div>
	);
}
