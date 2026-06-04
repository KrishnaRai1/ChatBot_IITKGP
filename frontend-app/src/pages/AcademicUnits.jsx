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
			{ name: 'Aerospace Engineering', code: 'AE' },
			{ name: 'Agricultural and Food Engineering', code: 'AG' },
			{ name: 'Architecture and Regional Planning', code: 'AR' },
			{ name: 'Artificial Intelligence', code: 'AI' },
			{ name: 'Chemical Engineering', code: 'CH' },
			{ name: 'Civil Engineering', code: 'CE' },
			{ name: 'Computer Science and Engineering', code: 'CS' },
			{ name: 'Electrical Engineering', code: 'EE' },
			{ name: 'Electronics and Electrical Communication Engineering', code: 'EC' },
			{ name: 'Mechanical Engineering', code: 'ME' },
			{ name: 'Metallurgical and Materials Engineering', code: 'MT' },
			{ name: 'Mining Engineering', code: 'MI' },
			{ name: 'Ocean Engineering and Naval Architecture', code: 'NA' },
			{ name: 'Industrial and Systems Engineering', code: 'IM' },
		],
	},
	{
		id: 'fos',
		tag: 'Sciences',
		title: 'Faculty of Sciences (FoS)',
		desc: 'Includes Chemistry, Mathematics, Physics, Geology and Geophysics, and interdisciplinary centres like the Centre for Ocean, River, Atmosphere and Land Sciences (CORAL). Offers BSc, integrated, MSc, and PhD programs and supports science teaching across all engineering degrees.',
		units: [
			{ name: 'Chemistry', code: 'CY' },
			{ name: 'Mathematics', code: 'MA' },
			{ name: 'Physics', code: 'PH' },
			{ name: 'Geology and Geophysics', code: 'GG' },
			{ name: 'Centre for Ocean, River, Atmosphere and Land Sciences (CORAL)', code: 'CL' },
		],
	},
	{
		id: 'fobb',
		tag: 'Biosciences & Biotechnology',
		title: 'Faculty of Biosciences and Biotechnology',
		desc: 'Offers biosciences, biotechnology, medical technology, and bioenergy-related programs at PG and PhD levels. Participates in interdisciplinary health and life-science projects.',
		units: [
			{ name: 'Department of Bioscience and Biotechnology', code: 'BT' },
			{ name: 'Centre of Excellence in Affordable Healthcare', code: 'FH' },
			{ name: 'P.K. Sinha Centre for Bioenergy and Renewables', code: 'BE' },
			{ name: 'School of Medical Science and Technology', code: 'MM' },
		],
	},
	{
		id: 'fis',
		tag: 'Interdisciplinary',
		title: 'Faculty of Interdisciplinary Studies',
		desc: 'Hosts interdisciplinary centres and schools spanning arts, policy, sustainability, technology, and social sciences. Also includes the Rajiv Gandhi School of Intellectual Property Law and Vinod Gupta School of Management.',
		units: [
			{ name: 'Academy of Classical and Folk Arts', code: 'AF' },
			{ name: 'Centre for Interdisciplinary and Convergent Technologies', code: 'AT' },
			{ name: 'Centre for Computational and Data Sciences', code: 'CD' },
			{ name: 'Centre for Rural Development and Innovative Sustainable Technology', code: 'RD' },
			{ name: 'Centre for Sustainable and Community Development', code: 'DC' },
			{ name: 'Centre of Excellence for Indian Knowledge Systems', code: 'KS' },
			{ name: 'Centre for Sustainable Development', code: 'DS' },
			{ name: 'Deysarkar Centre of Excellence in Petroleum Engineering', code: 'DE' },
			{ name: 'Education', code: 'SD' },
			{ name: 'Energy Science and Engineering', code: 'ES' },
			{ name: 'Environmental Science and Engineering', code: 'EF' },
			{ name: 'Humanities and Social Sciences', code: 'HS' },
			{ name: 'Materials Science Centre', code: 'MS' },
			{ name: 'Nano Science and Technology', code: 'NT' },
			{ name: 'Partha Ghosh School of Leadership', code: 'AP' },
			{ name: 'Rajendra Mishra School of Engg Entrepreneurship', code: 'RJ' },
			{ name: 'Rekhi Centre of Excellence for the Science of Happiness', code: 'RX' },
			{ name: 'School of Water Resources', code: 'WM' },
			{ name: 'Rajiv Gandhi School of Intellectual Property Law', code: 'IP' },
			{ name: 'Vinod Gupta School of Management', code: 'BM' },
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
						<div className={styles.facultyNav}>
							{faculties.map(faculty => (
								<a
									key={faculty.id}
									href={`#${faculty.id}`}
									className={styles.facultyNavItem}
								>
									<h2 className={styles.facultyNavTitle}>{faculty.title}</h2>
									<span className={styles.facultyNavIcon}>⊕</span>
								</a>
							))}
						</div>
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
								<a
									key={unit.name}
									href={`https://www.iitkgp.ac.in/department/${unit.code}`}
									target="_blank"
									rel="noopener noreferrer"
									className={styles.card}
								>
									<div className={styles.cardTitle}>{unit.name}</div>
								</a>
							))}
						</div>
					</section>
				))}
			</div>
		</div>
	);
}
