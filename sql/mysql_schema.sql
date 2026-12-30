-- Optional MySQL 9.4 setup script for LifeLine AI
-- Run inside MySQL 9.4 CLI:
--   SOURCE sql/mysql_schema.sql;
-- Then install PyMySQL (`pip install pymysql`) and set in `.env`:
--   DATABASE_URL=mysql+pymysql://root:YOUR_PASSWORD@127.0.0.1:3306/lifeline_ai?charset=utf8mb4

CREATE DATABASE IF NOT EXISTS lifeline_ai
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE lifeline_ai;

CREATE TABLE IF NOT EXISTS users (
  id INT NOT NULL AUTO_INCREMENT,
  username VARCHAR(80) NOT NULL,
  email VARCHAR(255) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  email_notifications BOOLEAN NOT NULL DEFAULT TRUE,
  research_updates BOOLEAN NOT NULL DEFAULT FALSE,
  security_alerts BOOLEAN NOT NULL DEFAULT TRUE,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login_at DATETIME NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uq_users_username (username),
  UNIQUE KEY uq_users_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS auth_sessions (
  id INT NOT NULL AUTO_INCREMENT,
  token_hash VARCHAR(64) NOT NULL,
  user_id INT NOT NULL,
  expires_at DATETIME NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uq_auth_sessions_token_hash (token_hash),
  INDEX idx_auth_sessions_user_id (user_id),
  INDEX idx_auth_sessions_expires_at (expires_at),
  CONSTRAINT fk_auth_sessions_user FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS predictions (
  id INT NOT NULL AUTO_INCREMENT,
  disease VARCHAR(50) NOT NULL,
  disease_display VARCHAR(80) NOT NULL,
  result_label VARCHAR(100) NOT NULL,
  is_positive BOOLEAN NOT NULL DEFAULT FALSE,
  probability DOUBLE NOT NULL,
  model_name VARCHAR(80) NOT NULL DEFAULT 'xgboost',
  inputs_json JSON NOT NULL,
  contributions_json JSON NOT NULL,
  insights_json JSON NULL,
  insights_source VARCHAR(40) NULL,
  user_ref VARCHAR(128) NOT NULL DEFAULT 'guest',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  INDEX idx_predictions_disease (disease),
  INDEX idx_predictions_user_ref (user_ref),
  INDEX idx_predictions_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS uploaded_reports (
  id INT NOT NULL AUTO_INCREMENT,
  filename VARCHAR(255) NOT NULL,
  file_type VARCHAR(40) NOT NULL,
  extracted_text_preview TEXT NOT NULL,
  extracted_metrics_json JSON NOT NULL,
  suggested_disease VARCHAR(50) NULL,
  user_ref VARCHAR(128) NOT NULL DEFAULT 'guest',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  INDEX idx_reports_user_ref (user_ref),
  INDEX idx_reports_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS chat_sessions (
  id INT NOT NULL AUTO_INCREMENT,
  session_id VARCHAR(64) NOT NULL,
  title VARCHAR(120) NOT NULL DEFAULT 'New Chat',
  user_ref VARCHAR(128) NOT NULL DEFAULT 'guest',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uq_chat_sessions_session_id (session_id),
  INDEX idx_chat_sessions_user_ref (user_ref),
  INDEX idx_chat_sessions_updated_at (updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS chat_messages (
  id INT NOT NULL AUTO_INCREMENT,
  session_id VARCHAR(64) NOT NULL DEFAULT 'default',
  role VARCHAR(20) NOT NULL,
  content TEXT NOT NULL,
  user_ref VARCHAR(128) NOT NULL DEFAULT 'guest',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  INDEX idx_chat_session (session_id),
  INDEX idx_chat_user_ref (user_ref),
  INDEX idx_chat_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
