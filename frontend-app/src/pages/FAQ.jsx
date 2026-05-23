import React from 'react';
import Accordion from '../components/Accordion';

function FAQ() {
    const faqs = [
        {
            title: "Where is IIT Kharagpur located?",
            content: "IIT Kharagpur is located in Kharagpur, West Bengal, India. It's situated about 120 km west of Kolkata."
        },
        {
            title: "When was IIT Kharagpur established?",
            content: "Established in 1951, IIT Kharagpur is the oldest and first of the prestigious Indian Institutes of Technology set up by the Government of India."
        },
        {
            title: "What are the common modes of admission?",
            content: "Undergraduate admissions are primarily through the JEE Advanced. Postgraduate admissions typically involve GATE for M.Tech, and JAM for M.Sc. CAT is used for the management programs at VGSOM."
        },
        {
            title: "Does IIT Kharagpur offer medical programs?",
            content: "Yes, through the Dr B C Roy Multi Speciality Medical Research Centre, the institute integrates technology and healthcare, offering specialized medical programs and cutting-edge research opportunities."
        },
        {
            title: "What facilities are available on campus?",
            content: "The fully residential campus spread over 2,100 acres offers top-tier academic facilities, massive central libraries, robust sports complexes, numerous student clubs, and multiple residence halls."
        }
    ];

    return (
        <main className="hero" style={{ flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', paddingTop: '4rem' }}>
            <div className="hero-content" style={{ maxWidth: '900px', width: '100%', margin: '0 auto' }}>
                <h2 style={{ marginBottom: '1rem' }}>Frequently Asked Questions</h2>
                <p style={{ color: 'var(--text-secondary)', marginBottom: '2rem', fontSize: '1.2rem' }}>
                    Find answers to common inquiries about IIT Kharagpur's history, programs, and campus life.
                </p>
                <Accordion items={faqs} />
            </div>
        </main>
    );
}

export default FAQ;
