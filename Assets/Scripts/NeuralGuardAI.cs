using System;
using System.IO;
using UnityEngine;
using UnityEngine.AI;

[RequireComponent(typeof(NavMeshAgent))]
public class NeuralGuardAI : MonoBehaviour
{
    [Header("Scene References")]
    public Transform player;
    public Transform[] patrolPoints;
    public string weightsFileName = "guard_mlp_weights.json";

    [Header("Sensors & Movement")]
    public float visionRange = 12f;
    [Range(1f, 180f)] public float visionFov = 70f;
    public float maxSprintNoise = 8f;
    public float lookDuration = 2.5f;
    public LayerMask obstacleMask;

    [Header("Debug Readout")]
    [SerializeField] private bool weightsLoaded = false;
    [SerializeField] private int currentAction = 2; // 0=Chase, 1=Investigate, 2=Patrol
    [SerializeField] private float[] lastLogits = new float[3];

    [Serializable]
    private class MlpWeightsData
    {
        public int inFeatures;
        public int hiddenSize;
        public int outFeatures;
        public float[] w1;
        public float[] b1;
        public float[] w2;
        public float[] b2;
    }

    private NavMeshAgent _agent;
    private PlayerCubeMover _playerMover;
    private MlpWeightsData _weights;

    private Vector3 _investigatePos;
    private bool _hasInvestigatePos;
    private float _lookTimer;
    private int _patrolIndex;

    private void Awake()
    {
        _agent = GetComponent<NavMeshAgent>();
        ResolvePlayerMover();
        LoadWeights();
    }

    private void ResolvePlayerMover()
    {
        if (_playerMover == null && player != null)
        {
            _playerMover = player.GetComponentInParent<PlayerCubeMover>();
        }
    }

    private void LoadWeights()
    {
        string path = Path.Combine(Application.streamingAssetsPath, weightsFileName);
        if (!File.Exists(path))
        {
            Debug.LogWarning($"MLP weights not found at {path}. Falling back to patrol.");
            weightsLoaded = false;
            return;
        }

        string json = File.ReadAllText(path);
        _weights = JsonUtility.FromJson<MlpWeightsData>(json);

        weightsLoaded = _weights != null
            && _weights.w1 != null && _weights.w1.Length == _weights.hiddenSize * _weights.inFeatures
            && _weights.b1 != null && _weights.b1.Length == _weights.hiddenSize
            && _weights.w2 != null && _weights.w2.Length == _weights.outFeatures * _weights.hiddenSize
            && _weights.b2 != null && _weights.b2.Length == _weights.outFeatures;

        if (!weightsLoaded)
        {
            Debug.LogWarning("MLP weights JSON structure mismatch. Re-run train_guard_mlp.py and copy to StreamingAssets.");
        }
    }

    private void Update()
    {
        if (player == null || !_agent.isOnNavMesh) return;
        ResolvePlayerMover();

        float[] features = BuildFeatureVector();
        if (weightsLoaded)
        {
            lastLogits = ForwardMlp(features);
            currentAction = ArgMax(lastLogits);
        }
        else
        {
            currentAction = 2;
        }

        bool isPerched = features[4] > 0.5f;
        ExecuteAction(currentAction, isPerched);
    }

    private float[] BuildFeatureVector()
    {
        Vector3 eyePos = transform.position + Vector3.up * 1.4f;
        Vector3 playerCenter = player.position + Vector3.up * 0.5f;
        Vector3 toPlayer = playerCenter - eyePos;
        float dist = toPlayer.magnitude;

        Vector3 flatForward = new Vector3(transform.forward.x, 0f, transform.forward.z).normalized;
        Vector3 flatDir = new Vector3(toPlayer.x, 0f, toPlayer.z).normalized;
        float angle = Vector3.Angle(flatForward, flatDir);

        bool inRangeAndFov = dist <= visionRange && angle <= visionFov * 0.5f;
        bool blocked = dist > 0.001f && Physics.Raycast(eyePos, toPlayer.normalized, dist, obstacleMask);
        float hasLos = (inRangeAndFov && !blocked) ? 1f : 0f;

        float noise = _playerMover != null ? _playerMover.CurrentNoiseRadius : 0f;
        float isPerched = (_playerMover != null && _playerMover.IsPerchedOnPillar) ? 1f : 0f;

        float distNorm = Mathf.Clamp(dist / Mathf.Max(0.01f, visionRange), 0f, 1.5f);
        float angleNorm = Mathf.Clamp(angle / Mathf.Max(0.01f, visionFov * 0.5f), 0f, 1.5f);
        float noiseNorm = Mathf.Clamp(noise / Mathf.Max(0.01f, maxSprintNoise), 0f, 1f);

        return new[] { distNorm, angleNorm, hasLos, noiseNorm, isPerched };
    }

    private float[] ForwardMlp(float[] x)
    {
        int inSize = _weights.inFeatures;
        int hiddenSize = _weights.hiddenSize;
        int outSize = _weights.outFeatures;

        float[] h = new float[hiddenSize];
        for (int i = 0; i < hiddenSize; i++)
        {
            float sum = _weights.b1[i];
            int rowOffset = i * inSize;
            for (int j = 0; j < inSize && j < x.Length; j++)
            {
                sum += _weights.w1[rowOffset + j] * x[j];
            }
            h[i] = Mathf.Max(0f, sum);
        }

        float[] logits = new float[outSize];
        for (int i = 0; i < outSize; i++)
        {
            float sum = _weights.b2[i];
            int rowOffset = i * hiddenSize;
            for (int j = 0; j < hiddenSize; j++)
            {
                sum += _weights.w2[rowOffset + j] * h[j];
            }
            logits[i] = sum;
        }

        return logits;
    }

    private int ArgMax(float[] values)
    {
        int bestIdx = 0;
        float bestVal = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestVal)
            {
                bestVal = values[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private void ExecuteAction(int action, bool isPerched)
    {
        if (isPerched)
        {
            _hasInvestigatePos = false;
            _lookTimer = 0f;
            _agent.updateRotation = true;
            PatrolStep();
            return;
        }

        if (action == 0) // Chase
        {
            _investigatePos = player.position;
            _hasInvestigatePos = true;
            _lookTimer = lookDuration;
            _agent.updateRotation = true;
            _agent.SetDestination(player.position);
        }
        else if (action == 1 && _hasInvestigatePos) // Investigate
        {
            _agent.updateRotation = true;
            _agent.SetDestination(_investigatePos);

            if (!_agent.pathPending && _agent.remainingDistance <= 0.7f)
            {
                _agent.updateRotation = false;
                _lookTimer -= Time.deltaTime;
                transform.Rotate(0f, 120f * Time.deltaTime, 0f);

                if (_lookTimer <= 0f)
                {
                    _hasInvestigatePos = false;
                    _agent.updateRotation = true;
                    PatrolStep();
                }
            }
        }
        else // Patrol
        {
            _agent.updateRotation = true;
            PatrolStep();
        }
    }

    private void PatrolStep()
    {
        if (patrolPoints == null || patrolPoints.Length == 0) return;

        if (!_agent.pathPending && _agent.remainingDistance <= 0.6f)
        {
            _patrolIndex = (_patrolIndex + 1) % patrolPoints.Length;
        }

        _agent.SetDestination(patrolPoints[_patrolIndex].position);
    }

    private void OnDrawGizmosSelected()
    {
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(transform.position, visionRange);

        if (_hasInvestigatePos)
        {
            Gizmos.color = Color.cyan;
            Gizmos.DrawSphere(_investigatePos + Vector3.up * 0.5f, 0.3f);
        }
    }
}