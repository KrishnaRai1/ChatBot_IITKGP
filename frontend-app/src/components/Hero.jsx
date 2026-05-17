import React from 'react';

function Hero() {
    const newsItems = [
        { type: 'ADMISSION', date: '15 Nov 2024', text: 'Admission Notice: PhD Programme 2024-25' },
        { type: 'ADMISSION', date: '8 Nov 2024', text: 'MTech Admissions 2024-25 — Result Announced' },
        { type: 'ADMISSION', date: '20 Oct 2024', text: 'BTech Lateral Entry Admissions Open' },
        { type: 'ADMISSION', date: '5 Oct 2024', text: 'International Students Admissions 2025 — Notice' }
    ];

    return (
        <main className="hero">
            <div className="hero-quote">
                <span className="quote-marks">“</span>
                <h2>"The roots of education are bitter, but the fruit is sweet."</h2>
                <p>— ARISTOTLE</p>
            </div>
            <div className="news-card">
                <h3>LATEST NEWS</h3>
                <div className="news-list">
                    {newsItems.map((item, idx) => (
                        <div className="news-item" key={idx}>
                            <span className="badge admission">{item.type}</span>
                            <span className="date">{item.date}</span>
                            <p>{item.text}</p>
                        </div>
                    ))}
                </div>
                <a href="#all-news" className="view-all">View all news →</a>
            </div>
        </main>
    );
}

export default Hero;
