import { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import './App.css';
import Navbar from './components/Navbar/Navbar';
import Hero from './components/Hero';
import Home from './pages/Home';
import Chatbot from './components/Chatbot';
import Footer from './components/Footer/Footer';
import SamplePage from './pages/SamplePage';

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
      <div className="page-layout">
        <Navbar toggleTheme={toggleTheme} theme={theme} />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/about" element={<SamplePage title="About" />} />
          <Route path="/academic-units" element={<SamplePage title="Academic Units" />} />
          <Route path="/information" element={<SamplePage title="Information" />} />
          <Route path="/programs" element={<SamplePage title="Programs" />} />
          <Route path="/documents" element={<SamplePage title="Documents" />} />
          <Route path="/news" element={<SamplePage title="News" />} />
          <Route path="/faq" element={<SamplePage title="FAQ" />} />
        </Routes>
        <Chatbot />
        <Footer />
      </div>
    </Router>
  );
}

export default App;
