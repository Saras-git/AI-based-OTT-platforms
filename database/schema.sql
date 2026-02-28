-- OTT Platform Database Schema
CREATE DATABASE IF NOT EXISTS ott_platform CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE ott_platform;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(80) UNIQUE NOT NULL,
    email VARCHAR(120) UNIQUE NOT NULL,
    password_hash VARCHAR(256) NOT NULL,
    role ENUM('admin','ott_owner','user') DEFAULT 'user',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP NULL,
    is_active BOOLEAN DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS content (
    id INT AUTO_INCREMENT PRIMARY KEY,
    show_id VARCHAR(20),
    type ENUM('Movie','TV Show') NOT NULL,
    title VARCHAR(500) NOT NULL,
    director VARCHAR(500),
    cast TEXT,
    country VARCHAR(500),
    date_added VARCHAR(100),
    release_year INT,
    rating VARCHAR(20),
    duration VARCHAR(50),
    listed_in TEXT,
    description TEXT,
    platform ENUM('Netflix','Amazon Prime','Disney+') NOT NULL,
    sentiment_score FLOAT DEFAULT 0.5,
    sentiment_label ENUM('Positive','Neutral','Negative') DEFAULT 'Neutral',
    prediction_label ENUM('Hit','Average','Flop') DEFAULT 'Average',
    engagement_score FLOAT DEFAULT 50.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_title (title(255)),
    INDEX idx_platform (platform),
    INDEX idx_type (type),
    INDEX idx_release_year (release_year)
);

CREATE TABLE IF NOT EXISTS reviews (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    content_id INT,
    rating FLOAT,
    review_text TEXT,
    sentiment_label VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (content_id) REFERENCES content(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    content_id INT,
    model_used VARCHAR(50),
    prediction_label VARCHAR(20),
    confidence_score FLOAT,
    engagement_score FLOAT,
    feature_importance TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (content_id) REFERENCES content(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NULL,
    action VARCHAR(200),
    details TEXT,
    ip_address VARCHAR(45),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
);
