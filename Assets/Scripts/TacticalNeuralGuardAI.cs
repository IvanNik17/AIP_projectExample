using System;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.AI;

[RequireComponent(typeof(NavMeshAgent))]
public class TacticalNeuralGuardAI : MonoBehaviour
{
    [Header("Scene References")]
    public Transform player;
    public Transform[] patrolPoints;
    public ModelAsset policyModelAsset;

    [Header("Sensors & Tactics")]
    public float visionRange = 12f;
    [Range(1f, 180f)] public float visionFov = 70f;
    public float maxSprintNoise = 8f;
    public float flankDistance = 3.5f;
    public float lookDuration = 2.5f;
    public float memoryDecayRate = 0.35f;
    public LayerMask obstacleMask;

    [Header("Debug Readout")]
    [SerializeField] private int currentAction = 3; // 0=Chase, 1=Flank, 2=Investigate, 3=Patrol
    [SerializeField] private float sightMemory = 0f;
    [SerializeField] private float[] lastLogits = new float[4];

    private NavMeshAgent _agent;
    private PlayerCubeMover _playerMover;
    private Model _runtimeModel;
    private Worker _worker;

    private float _prevDistNorm = 1.0f;
    private float _prevHasLos = 0f;
    private float _prevNoiseNorm = 0f;

    private Vector3 _lastKnownPos;
    private Vector3 _flankTargetPos;
    private bool _hasTargetPos;
    private bool _hasFlankPos;
    private float _lookTimer;
    private int _patrolIndex;

    private void Awake()
    {
        _agent = GetComponent<NavMeshAgent>();
        ResolvePlayerMover();

        if (policyModelAsset != null)
        {
            _runtimeModel = ModelLoader.Load(policyModelAsset);
            _worker = new Worker(_runtimeModel, BackendType.CPU);
        }
        else
        {
            Debug.LogWarning("Assign policyModelAsset (guard_tactical_policy.onnx) to use neural inference.");
        }
    }

    private void ResolvePlayerMover()
    {
        if (_playerMover == null && player != null)
        {
            _playerMover = player.GetComponentInParent<PlayerCubeMover>();
        }
    }

    private void Update()
    {
        if (player == null || !_agent.isOnNavMesh) return;
        ResolvePlayerMover();

        float[] obs = BuildObservation(out float distNorm, out float hasLos, out float noiseNorm, out float isPerched);

        if (_worker != null)
        {
            using var inputTensor = new Tensor<float>(new TensorShape(1, obs.Length), obs);
            _worker.Schedule(inputTensor);

            using var outputTensor = _worker.PeekOutput() as Tensor<float>;
            if (outputTensor != null)
            {
                float[] cpuOut = outputTensor.DownloadToArray();
                int count = Mathf.Min(cpuOut.Length, lastLogits.Length);
                for (int i = 0; i < count; i++)
                {
                    lastLogits[i] = cpuOut[i];
                }
                currentAction = ArgMax(lastLogits);
            }
        }
        else
        {
            currentAction = 3;
        }

        ExecuteTacticalAction(currentAction, isPerched > 0.5f);

        _prevDistNorm = distNorm;
        _prevHasLos = hasLos;
        _prevNoiseNorm = noiseNorm;
    }

    private int ArgMax(float[] values)
    {
        if (values == null || values.Length == 0) return 3; // Fallback: Patrol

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

    private float[] BuildObservation(out float distNorm, out float hasLos, out float noiseNorm, out float isPerched)
    {
        Vector3 eyePos = transform.position + Vector3.up * 1.4f;
        Vector3 playerCenter = player.position + Vector3.up * 0.5f;
        Vector3 toPlayer = playerCenter - eyePos;
        float dist = toPlayer.magnitude;

        Vector3 flatForward = new Vector3(transform.forward.x, 0f, transform.forward.z).normalized;
        Vector3 flatDir = new Vector3(toPlayer.x, 0f, toPlayer.z).normalized;
        float angle = Vector3.Angle(flatForward, flatDir);

        float signedAngle = Vector3.SignedAngle(flatForward, flatDir, Vector3.up);
        float signedAngleNorm = Mathf.Clamp(signedAngle / 90f, -1f, 1f);

        bool inRangeAndFov = dist <= visionRange && angle <= visionFov * 0.5f;
        bool blocked = dist > 0.001f && Physics.Raycast(eyePos, toPlayer.normalized, dist, obstacleMask);
        hasLos = (inRangeAndFov && !blocked) ? 1f : 0f;

        float noise = _playerMover != null ? _playerMover.CurrentNoiseRadius : 0f;
        isPerched = (_playerMover != null && _playerMover.IsPerchedOnPillar) ? 1f : 0f;

        distNorm = Mathf.Clamp(dist / Mathf.Max(0.01f, visionRange), 0f, 1.5f);
        float angleNorm = Mathf.Clamp(angle / Mathf.Max(0.01f, visionFov * 0.5f), 0f, 1.5f);
        noiseNorm = Mathf.Clamp(noise / Mathf.Max(0.01f, maxSprintNoise), 0f, 1f);

        bool heard = noiseNorm >= 0.55f && distNorm <= 0.75f;
        if (isPerched > 0.5f)
        {
            sightMemory = Mathf.Max(0f, sightMemory - memoryDecayRate * 2f * Time.deltaTime);
        }
        else if (hasLos > 0.5f || heard)
        {
            sightMemory = 1f;
            _lastKnownPos = player.position;
            _hasTargetPos = true;
        }
        else
        {
            sightMemory = Mathf.Max(0f, sightMemory - memoryDecayRate * Time.deltaTime);
        }

        return new[]
        {
            distNorm,
            angleNorm,
            hasLos,
            noiseNorm,
            isPerched,
            _prevDistNorm,
            _prevHasLos,
            _prevNoiseNorm,
            signedAngleNorm,
            sightMemory
        };
    }

    private void ExecuteTacticalAction(int action, bool isPerched)
    {
        if (isPerched)
        {
            _hasTargetPos = false;
            _hasFlankPos = false;
            _lookTimer = 0f;
            _agent.updateRotation = true;
            PatrolStep();
            return;
        }

        if (action == 0) // Chase
        {
            _lastKnownPos = player.position;
            _hasTargetPos = true;
            _hasFlankPos = false;
            _lookTimer = lookDuration;
            _agent.updateRotation = true;
            _agent.SetDestination(player.position);
        }
        else if (action == 1) // Flank
        {
            if (!_hasFlankPos)
            {
                Vector3 dir = (player.position - transform.position);
                dir.y = 0f;
                if (dir.sqrMagnitude < 0.01f) dir = transform.forward;
                dir.Normalize();

                Vector3 lateral = Vector3.Cross(Vector3.up, dir).normalized;
                float side = (Vector3.SignedAngle(transform.forward, dir, Vector3.up) >= 0f) ? 1f : -1f;
                Vector3 candidate = player.position + lateral * (side * flankDistance);

                if (NavMesh.SamplePosition(candidate, out NavMeshHit hit, 2.5f, NavMesh.AllAreas))
                {
                    _flankTargetPos = hit.position;
                    _hasFlankPos = true;
                }
                else
                {
                    _flankTargetPos = player.position;
                    _hasFlankPos = true;
                }
            }

            _agent.updateRotation = true;
            _agent.SetDestination(_flankTargetPos);

            if (!_agent.pathPending && _agent.remainingDistance <= 0.7f)
            {
                _hasFlankPos = false;
            }
        }
        else if (action == 2 && _hasTargetPos) // Investigate
        {
            _hasFlankPos = false;
            _agent.updateRotation = true;
            _agent.SetDestination(_lastKnownPos);

            if (!_agent.pathPending && _agent.remainingDistance <= 0.7f)
            {
                _agent.updateRotation = false;
                _lookTimer -= Time.deltaTime;
                transform.Rotate(0f, 120f * Time.deltaTime, 0f);

                if (_lookTimer <= 0f)
                {
                    _hasTargetPos = false;
                    _agent.updateRotation = true;
                    PatrolStep();
                }
            }
        }
        else // Patrol
        {
            _hasFlankPos = false;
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

    private void OnDestroy()
    {
        _worker?.Dispose();
    }

    private void OnDrawGizmosSelected()
    {
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(transform.position, visionRange);

        if (_hasFlankPos)
        {
            Gizmos.color = Color.magenta;
            Gizmos.DrawSphere(_flankTargetPos + Vector3.up * 0.5f, 0.35f);
        }
        else if (_hasTargetPos)
        {
            Gizmos.color = Color.cyan;
            Gizmos.DrawSphere(_lastKnownPos + Vector3.up * 0.5f, 0.3f);
        }
    }
}