import usePageTitle from '../hooks/usePageTitle';
import { Link } from 'react-router-dom';
import styles from '../styles/PageLayout.module.css';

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

				<section className={styles.pageSection} id="academic-rules">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Regulations</span>
						<h2 className={styles.sectionTitle}>Academic Rules and Regulations</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							Academic rules and regulations define curricula structure, credit requirements, performance
							criteria, progression rules, and graduation conditions for different programs. These are
							maintained centrally and periodically updated for new admission batches.
						</p>
						<p>
							The <a href="https://www.iitkgp.ac.in/navpage/academics" target="_blank" rel="noreferrer">Academics page</a> links
							to "Academic Rules and Regulations," including UG Rules and Regulations (for admission
							batches up to 2023) and related documents. These cover:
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
							For the complete rule books, visit the <Link to="/documents">Documents</Link> page.
						</p>
					</div>
				</section>

				<section className={styles.pageSection} id="fellowship">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Funding</span>
						<h2 className={styles.sectionTitle}>Fellowships</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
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
					</div>
				</section>

				<section className={styles.pageSection} id="internship">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Internship</span>
						<h2 className={styles.sectionTitle}>Internships</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							Internship opportunities span institute-structured requirements embedded in UG/PG curricula,
							department/faculty-facilitated internships, and external programs. Many industry interactions
							and internship/recruitment processes are coordinated through the Career Development Centre,
							linked from the{' '}
							<a href="https://www.iitkgp.ac.in/navpage/student" target="_blank" rel="noreferrer">Students page</a>.
						</p>
						<ul>
							<li>Internships during vacation periods are generally permitted without formal approval.</li>
							<li>Semester internships require prior written approval from the faculty advisor and the Academic Section.</li>
							<li>Research scholars must obtain supervisor and DPGC approval before any external internship.</li>
							<li>Credit-bearing internship courses are available in select programmes.</li>
							<li>An internship report must be submitted to the department upon completion.</li>
						</ul>
					</div>
				</section>

				<section className={styles.pageSection} id="degree-certificate">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Documents</span>
						<h2 className={styles.sectionTitle}>Degree Certificate, Transcripts, and Verification</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							Students and alumni can request degree verification, transcripts, and various certificates
							through the dedicated online portal. The Academic Section oversees issuance of these official
							academic documents, and the ERP provides a structured request and payment workflow.
						</p>
						<ul>
							<li><strong>Provisional Certificate:</strong> Issued upon completion of all academic requirements. Available from the Academic Section.</li>
							<li><strong>Original Degree Certificate:</strong> Awarded at the annual convocation ceremony.</li>
							<li><strong>Transcripts:</strong> Requestable via the{' '}
								<a href="https://www.iitkgp.ac.in/navpage/student" target="_blank" rel="noreferrer">ERP student portal</a> with applicable processing fees.
							</li>
							<li><strong>Degree Verification:</strong> Third-party verification available through the online portal linked on the Students page.</li>
							<li><strong>Duplicate Certificate:</strong> Available upon application with affidavit and prescribed fee.</li>
						</ul>
						<p>
							Access the portal via the{' '}
							<a href="https://www.iitkgp.ac.in/navpage/student" target="_blank" rel="noreferrer">
								Degree Verification / Transcripts / Certificates link on the Students page
							</a>.
						</p>
					</div>
				</section>

				<section className={styles.pageSection} id="noc">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Clearance</span>
						<h2 className={styles.sectionTitle}>NOC and Official Permissions</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
						<p>
							No Objection Certificates (NOC) for purposes such as internships, external projects, higher
							studies applications, or educational loans are processed through the Academic Section and
							respective departments. Students typically route NOC requests via ERP or prescribed forms
							to the relevant academic unit and then to the Academic Section.
						</p>
						<ul>
							<li>Submit NOC requests via{' '}
								<a href="https://www.iitkgp.ac.in/navpage/student" target="_blank" rel="noreferrer">ERP</a> or
								the prescribed form at least <strong>2 weeks in advance</strong>.
							</li>
							<li>Research scholars must obtain supervisor endorsement before applying.</li>
							<li>NOCs for external examinations (UPSC, State PSC, etc.) require prior intimation to the faculty advisor.</li>
							<li>NOC for passport/visa is typically issued within 3 working days.</li>
						</ul>
						<p>Download the NOC request form from the <Link to="/documents">Documents</Link> page.</p>
					</div>
				</section>

				<section className={styles.pageSection} id="academic-calendar">
					<div className={styles.sectionHeader}>
						<span className={styles.sectionTag}>Dates & Schedule</span>
						<h2 className={styles.sectionTitle}>Academic Calendar and Key Dates</h2>
						<div className={styles.sectionDivider} />
					</div>
					<div className={styles.prose}>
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
							<a href="https://www.iitkgp.ac.in/academic-calendarug" target="_blank" rel="noreferrer">
								Institute Academic Calendar page
							</a>.
						</p>
					</div>
				</section>

			</div>
		</div>
	);
}
