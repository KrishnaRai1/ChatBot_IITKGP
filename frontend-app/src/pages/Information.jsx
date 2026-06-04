import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import { useState } from 'react';
import styles from '../styles/PageLayout.module.css';
import informationStyles from './Information.module.css'

function AccordionSection({ id, tag, title, summary, children }) {
	const [open, setOpen] = useState(false);

	return (
		<section className={styles.pageSection} id={id}>
			<button
				className={informationStyles.accordionHeader}
				onClick={() => setOpen(!open)}
				type="button"
			>
				<div>
					<span className={styles.sectionTag}>{tag}</span>
					<h2 className={styles.sectionTitle}>{title}</h2>
					<div className={styles.sectionDivider} />
					<div style={{height: 10}}></div>
					{!open && (
						<p className={informationStyles.accordionSummary}>
							{summary}
						</p>
					)}
				</div>

				<span
					className={`${informationStyles.accordionIcon} ${
						open ? informationStyles.accordionOpen : ''
					}`}
				>
					⌄
				</span>
			</button>
			
			{open && (
				<>
					
					<div className={styles.prose}>
						{children}
					</div>
				</>
			)}
		</section>
	);
}

export default function Information() {
	usePageTitle('Information');
	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>Information</span>
						</div>
						<h1 className={styles.pageTitle}>Information</h1>
						<p className={styles.pageSubtitle}>
							Academic rules, fellowships, internships, certificates, and essential procedures — all in one place.
						</p>
					</div>
				</div>
			</div>

			<div className="container">
				<AccordionSection
					id="admission-manuals"
					tag="Admissions"
					title="Admission Procedures and Student Onboarding"
					summary="Reporting, document verification, registration, fee payment, hostel allocation, and institute joining procedures."
				>
					<p>
						The Admission Manuals are official guides for students who have been offered admission to
						IIT Kharagpur. They explain the steps that must be completed before a student can officially
						join the institute and begin their studies.
					</p>

					<p>
						Separate manuals are provided for Undergraduate (UG), Postgraduate (PG), Research Scholar (RS),
						and Preparatory programme students. Each manual contains detailed instructions specific to that
						programme, helping students complete all required admission formalities smoothly. These include:
					</p>

					<ul>
						<li>Important admission and reporting dates</li>
						<li>Documents required for verification</li>
						<li>Fee payment instructions</li>
						<li>ERP registration and account setup</li>
						<li>Hostel allocation and accommodation details</li>
						<li>Medical examination requirements</li>
						<li>Academic registration procedures</li>
						<li>Information for sponsored and international students</li>
						<li>Campus facilities and student support services</li>
						<li>Important contacts for admission-related help</li>
					</ul>

					<p>
						Newly admitted students should read the manual for their programme carefully and complete all
						required steps within the specified deadlines to avoid delays in registration.
					</p>

					<p>
						The latest admission manuals can be found on the <a href={`documents#adm-manuals`}>Documents</a> page.
					</p>
				</AccordionSection>

				<AccordionSection 
					id="academic-rules"
					tag="Regulations"
					title="Academic Rules and Regulations"
					summary="Curriculum structure, grading, registration rules, academic standing, and graduation requirements."
				>
					<p>
						Academic rules and regulations define curricula structure, credit requirements, performance
						criteria, progression rules, and graduation conditions for different programs. These are
						maintained centrally and periodically updated for new admission batches.
					</p>
					<p>
						The institute publishes comprehensive Academic Rules and Regulations for undergraduate,
						postgraduate, dual-degree, and doctoral programmes. These documents govern academic
						progression and provide the framework for teaching, evaluation, and graduation. Key areas
						covered include:
					</p>
					<ul>
						<li>Programme structure and credit distribution</li>
						<li>Registration norms and add/drop rules</li>
						<li>Performance indices (SGPA, CGPA) and backlog policies</li>
						<li>Academic probation and withdrawal conditions</li>
						<li>Change of programme procedures</li>
						<li>Graduation requirements for each programme type</li>
					</ul>
					<p>
						For the complete rule books, visit the <a href={`documents#rule-books`}>Documents</a> page.
					</p>
				</AccordionSection>

				<AccordionSection 
					id="fellowship"
					tag="Funding"
					title="Fellowships"
					summary="PMRF, GATE assistantships, institute funding, project assistantships, and external fellowships."
				>
					<p>
						Fellowship-related information is closely tied to research and postgraduate programs.
						Available schemes include GATE-based assistantships, Institute assistantships, external
						funding, and national schemes. Additional details are available via the research, admissions,
						or specific program pages.
					</p>
					<ul>
						<li><strong>PMRF (Prime Minister's Research Fellowship):</strong> For PhD students with exceptional academic records. Monthly stipend of ₹70,000–80,000.</li>
						<li><strong>GATE-based Assistantship:</strong> Mandatory for GATE-qualified M.Tech students as per MHRD norms.</li>
						<li><strong>Institute Assistantship:</strong> Available to eligible PhD scholars not covered by other schemes.</li>
						<li><strong>Project Assistantship:</strong> Funded through sponsored research projects; amount varies by project.</li>
						<li><strong>External Fellowships:</strong> CSIR, UGC, DST, DBT, and other national fellowships are accepted.</li>
					</ul>
					<p>
						For fellowship applications and queries, contact the Fellowship & Scholarship Unit at{' '}
						<a href="mailto:fellowship@iitkgp.ac.in">fellowship@iitkgp.ac.in</a>.
					</p>
				</AccordionSection>

				<AccordionSection 
					id="internship"
					tag="Internship"
					title="Internships"
					summary="Industry, research, semester-long, and credit-bearing internship opportunities."
				>
					<p>
						Internship opportunities span institute-structured requirements embedded in UG/PG curricula,
						department/faculty-facilitated internships, and external programs. Many industry interactions
						and internship/recruitment processes are coordinated through coordinated through the{' '}
						<a href="https://cdc.iitkgp.ac.in" target="_blank" rel="noopener noreferrer">Career Development Centre</a>.
					</p>
					<ul>
						<li>Internships during vacation periods are generally permitted without formal approval.</li>
						<li>Semester internships require prior written approval from the faculty advisor and the Academic Section.</li>
						<li>Research scholars must obtain supervisor and DPGC approval before any external internship.</li>
						<li>Credit-bearing internship courses are available in select programmes.</li>
						<li>An internship report must be submitted to the department upon completion.</li>
					</ul>
				</AccordionSection>

				<AccordionSection 
					id="degree-certificate"
					tag="Documents"
					title="Degree Certificate, Transcripts, and Verification"
					summary="Request transcripts, provisional certificates, degree verification, and duplicate certificates."
				>
					<p>
						Students and alumni can request degree verification, transcripts, and various certificates
						through the dedicated online portal. The Academic Section oversees issuance of these official
						academic documents, and the ERP provides a structured request and payment workflow.
					</p>
					<ul>
						<li><strong>Provisional Certificate:</strong> Issued upon completion of all academic requirements. Available from the Academic Section.</li>
						<li><strong>Original Degree Certificate:</strong> Awarded at the annual convocation ceremony.</li>
						<li><strong>Transcripts:</strong> Requestable via the{' '}
							<a href="https://erp.iitkgp.ac.in/" target="_blank" rel="noreferrer">ERP student portal</a> with applicable processing fees.
						</li>
						<li><strong>Degree Verification:</strong> Third-party verification available through the online portal linked on the Students page.</li>
						<li><strong>Duplicate Certificate:</strong> Available upon application with affidavit and prescribed fee.</li>
					</ul>
				</AccordionSection>

				<AccordionSection 
					id="noc"
					tag="Clearance"
					title="NOC and Official Permissions"
					summary="Procedures for internship, project, examination, passport, and visa NOCs."
				>
					<p>
						No Objection Certificates (NOC) for purposes such as internships, external projects, higher
						studies applications, or educational loans are processed through the Academic Section and
						respective departments. Students typically route NOC requests via ERP or prescribed forms
						to the relevant academic unit and then to the Academic Section.
					</p>
					<ul>
						<li>Submit NOC requests via{' '}
							<a href="https://erp.iitkgp.ac.in/" target="_blank" rel="noreferrer">ERP</a> or
							the prescribed form at least <strong>2 weeks in advance</strong>.
						</li>
						<li>Research scholars must obtain supervisor endorsement before applying.</li>
						<li>NOCs for external examinations (UPSC, State PSC, etc.) require prior intimation to the faculty advisor.</li>
						<li>NOC for passport/visa is typically issued within 3 working days.</li>
					</ul>
					<p>Download the NOC request form from the <a href={`documents#forms`}>Documents</a> page.</p>
				</AccordionSection>

				<AccordionSection 
					id="academic-calendar"
					tag="Dates & Schedule"
					title="Academic Calendar and Key Dates"
					summary="Registration dates, examinations, vacations, grade submission deadlines, and convocation."
				>
					<p>
						The Academic Calendar specifies semester-wise timelines including registration dates, class
						periods, examinations, vacation, and grade submission deadlines. Separate calendars exist
						for UG and PG programs, and students are expected to follow the applicable calendar each year.
					</p>
					<ul>
						<li>The calendar is published before each semester begins.</li>
						<li>Separate UG and PG calendars may be issued each academic year.</li>
						<li>Key dates include registration windows, mid-semester exams, end-semester exams, grade submission, and convocation.</li>
					</ul>
					<p>
						View the current Academic Calendar on the{' '}
						<a href="https://www.iitkgp.ac.in/academic-calendar-ug" target="_blank" rel="noreferrer">
							Institute Academic Calendar page
						</a>.
					</p>
				</AccordionSection>
			</div>
		</div>
	);
}
