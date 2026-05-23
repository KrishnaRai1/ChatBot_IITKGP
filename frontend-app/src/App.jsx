import { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import './App.css';
import Navbar from './components/Navbar';
import Hero from './components/Hero';
import Chatbot from './components/Chatbot';
import Footer from './components/Footer';
import SamplePage from './pages/SamplePage';
import AcademicUnits from './pages/AcademicUnits';
import Programs from './pages/Programs';
import FAQ from './pages/FAQ';
import Documents from './pages/Documents';
import About from './pages/About';

function App() {
  const [theme, setTheme] = useState('dark');

  // Toggle theme on html element for proper CSS var application
  useEffect(() => {
    document.documentElement.className = `${theme}-theme`;
  }, [theme]);

  const toggleTheme = () => {
    setTheme(prev => (prev === 'dark' ? 'light' : 'dark'));
  };

  return (
    <Router>
      <div className="layout-container">
        <Navbar toggleTheme={toggleTheme} />
        <Routes>
          <Route path="/" element={<Hero />} />
          <Route path="/about" element={<About />} />
          <Route path="/academic-units" element={<AcademicUnits />} />
          <Route path="/programs" element={<Programs />} />
          <Route path="/documents" element={<Documents />} />
          <Route path="/news" element={<SamplePage title="News" />} />
          <Route path="/faq" element={<FAQ />} />
        </Routes>
        <Chatbot />
        <Footer />
      </div>
    </Router>
  );
}

export default App;
