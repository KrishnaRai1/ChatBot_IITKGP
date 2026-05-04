import React from 'react';
import Carousel from './Carousel';

function Hero() {
    const newsItems = [
        { type: 'ADMISSION', date: '15 Nov 2024', text: 'Admission Notice: PhD Programme 2024-25' },
        { type: 'ADMISSION', date: '8 Nov 2024', text: 'MTech Admissions 2024-25 — Result Announced' },
        { type: 'ADMISSION', date: '20 Oct 2024', text: 'BTech Lateral Entry Admissions Open' },
        { type: 'ADMISSION', date: '5 Oct 2024', text: 'International Students Admissions 2025 — Notice' }
    ];
    const carouselData = [
        { id: 1, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1775560266_4d3a4ed401629bcf5787.jpeg"},
        { id: 2, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1776770399_9a11694a31515470945e.jpeg"},
        { id: 3, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1773660961_822afcdd17628387fcf6.jpeg"},
        { id: 4, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1775293653_38f54693219493982d35.png" },
        { id: 5, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1776397225_be2a10d28d92b7640f6b.png" },
        { id: 6, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1775709234_741ea9cf039b71fb2ef3.png" },
        { id: 7, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1777027250_6ccaed0425004867479a.jpg" },
        { id: 8, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1772020867_04228f4ab12e7f9d6210.png" }
    ];

    return (
        <main className="hero-container">
            <div className="hero">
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
            </div>
            <Carousel data={carouselData} />
        </main>
    );
}

export default Hero;
