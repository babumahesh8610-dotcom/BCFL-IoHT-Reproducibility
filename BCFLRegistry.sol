// SPDX-License-Identifier: UNLICENSED
pragma solidity ^0.8.20;

/*
Research-only integrity registry for BCFL model artifacts.
No software license is granted by this file header; SPDX UNLICENSED
is a Solidity compiler metadata identifier.
*/
contract BCFLRegistry {
    struct Artifact {
        uint256 round;
        string clientId;
        string cid;
        bytes32 digest;
        uint256 timestamp;
        bool isGlobal;
    }

    Artifact[] private artifacts;
    mapping(bytes32 => bool) public digestRegistered;

    event ArtifactRegistered(
        uint256 indexed round,
        string clientId,
        string cid,
        bytes32 indexed digest,
        bool isGlobal
    );

    function registerArtifact(
        uint256 round,
        string calldata clientId,
        string calldata cid,
        bytes32 digest,
        bool isGlobal
    ) external {
        require(!digestRegistered[digest], "digest already registered");
        artifacts.push(Artifact(round, clientId, cid, digest, block.timestamp, isGlobal));
        digestRegistered[digest] = true;
        emit ArtifactRegistered(round, clientId, cid, digest, isGlobal);
    }

    function artifactCount() external view returns (uint256) {
        return artifacts.length;
    }

    function getArtifact(uint256 index) external view returns (Artifact memory) {
        require(index < artifacts.length, "index out of range");
        return artifacts[index];
    }
}
