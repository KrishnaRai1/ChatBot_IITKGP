//import usePageTitle from '../hooks/usePageTitle';
import QuoteBar from '../components/QuoteBar/QuoteBar';
import SectionPreview from '../components/SectionPreview/SectionPreview';

const sections = [
	{
		title: 'About Us',
		description:
			'The Academic Section is the administrative backbone of IIT Kharagpur\'s academic operations. We oversee administration, staffing, academic rules, and institutional governance to ensure a smooth and transparent academic experience for all stakeholders.',
		subItems: ['Administration', 'Staffs', 'Rules', 'Early Exit Rules'],
		ctaLabel: 'Know More',
		ctaPath: '/about',
	},
	{
		title: 'Academic Units',
		description:
			'IIT Kharagpur\'s academic units span four faculties and a set of research and innovation centres. Each unit designs curricula, conducts teaching, and drives research across engineering, sciences, management, law, and interdisciplinary areas.',
		subItems: ['Faculty of Engineering & Architecture', 'Faculty of Sciences', 'Faculty of Biosciences & Biotechnology', 'Faculty of Interdisciplinary Studies', 'Research & Innovation Centres'],
		ctaLabel: 'Explore Units',
		ctaPath: '/academic-units',
	},
	{
		title: 'Programs',
		description:
			'IIT Kharagpur offers a wide spectrum of academic programmes spanning undergraduate, postgraduate, research, and industry-specific tracks. Explore the full range of opportunities available across disciplines.',
		subItems: ['Undergraduate', 'Postgraduate', 'Research', 'Postdoc', 'International', 'Industry-specific'],
		ctaLabel: 'Explore Programs',
		ctaPath: '/programs',
	},
	{
		title: 'Information',
		description:
			'Access essential academic information including rules, fellowship details, internship policies, degree certificates, NOCs, and further resources. Everything you need to navigate your academic journey.',
		subItems: ['Academic Rules', 'Fellowship', 'Internship', 'Degree Certificate', 'NOC'],
		ctaLabel: 'View Information',
		ctaPath: '/information',
	},
	{
		title: 'Documents',
		description:
			'Find and download official documents, rule books, conference resources, and other academic materials. All documents are maintained and updated by the Academic Section.',
		subItems: ['Best Conference', 'Rule Books', 'Forms', 'Circulars'],
		ctaLabel: 'Browse Documents',
		ctaPath: '/documents',
	},
	{
		title: 'News',
		description:
			'Stay up to date with admission notices, deadlines, awards, and the latest rule changes from the Academic Section. Important announcements are published here regularly.',
		subItems: ['Admission Notice', 'Deadlines', 'Awards', 'New Rules'],
		ctaLabel: 'See All News',
		ctaPath: '/news',
	},
	{
		title: 'Contact Us',
		description:
			'Know exactly who to contact for various academic matters. Our contact directory maps each type of enquiry to the right person, unit, and details within the Academic Section.',
		subItems: ['Registration', 'Examination', 'Fellowship', 'Degree Verification'],
		ctaLabel: 'View Directory',
		ctaPath: '/contact',
	},
];

export default function Home() {
	//usePageTitle(null);
	return (
		<div>
			<QuoteBar quoteIndex={0} />
			{sections.map((section) => (
				<SectionPreview key={section.title} {...section} />
			))}
		</div>
	);
}
