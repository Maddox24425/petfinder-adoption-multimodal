CREATE TABLE IF NOT EXISTS breed_labels (
    BreedID INT PRIMARY KEY,
    Type INT NOT NULL,
    BreedName VARCHAR(128) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS color_labels (
    ColorID INT PRIMARY KEY,
    ColorName VARCHAR(64) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS state_labels (
    StateID INT PRIMARY KEY,
    StateName VARCHAR(128) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS pets_train (
    PetID VARCHAR(32) PRIMARY KEY,
    Type INT NOT NULL,
    Name VARCHAR(255) NULL,
    Age INT NOT NULL,
    Breed1 INT NOT NULL,
    Breed2 INT NOT NULL,
    Gender INT NOT NULL,
    Color1 INT NOT NULL,
    Color2 INT NOT NULL,
    Color3 INT NOT NULL,
    MaturitySize INT NOT NULL,
    FurLength INT NOT NULL,
    Vaccinated INT NOT NULL,
    Dewormed INT NOT NULL,
    Sterilized INT NOT NULL,
    Health INT NOT NULL,
    Quantity INT NOT NULL,
    Fee INT NOT NULL,
    State INT NOT NULL,
    RescuerID VARCHAR(64) NOT NULL,
    VideoAmt INT NOT NULL,
    PhotoAmt FLOAT NOT NULL,
    Description MEDIUMTEXT NULL,
    AdoptionSpeed TINYINT NOT NULL,
    INDEX idx_pets_rescuer (RescuerID),
    INDEX idx_pets_speed (AdoptionSpeed),
    INDEX idx_pets_state (State)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS pets_test (
    PetID VARCHAR(32) PRIMARY KEY,
    Type INT NOT NULL,
    Name VARCHAR(255) NULL,
    Age INT NOT NULL,
    Breed1 INT NOT NULL,
    Breed2 INT NOT NULL,
    Gender INT NOT NULL,
    Color1 INT NOT NULL,
    Color2 INT NOT NULL,
    Color3 INT NOT NULL,
    MaturitySize INT NOT NULL,
    FurLength INT NOT NULL,
    Vaccinated INT NOT NULL,
    Dewormed INT NOT NULL,
    Sterilized INT NOT NULL,
    Health INT NOT NULL,
    Quantity INT NOT NULL,
    Fee INT NOT NULL,
    State INT NOT NULL,
    RescuerID VARCHAR(64) NOT NULL,
    VideoAmt INT NOT NULL,
    PhotoAmt FLOAT NOT NULL,
    Description MEDIUMTEXT NULL,
    INDEX idx_pets_test_rescuer (RescuerID),
    INDEX idx_pets_test_state (State)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
