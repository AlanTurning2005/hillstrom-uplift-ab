CREATE OR REPLACE VIEW hillstrom AS
SELECT * FROM read_csv($csv_path, header = true);
