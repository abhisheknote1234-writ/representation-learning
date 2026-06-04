import React, { useEffect, useRef, useState } from 'react';
import './WorkflowView.css';
import {
  Eye, Layers, Zap, Target, Search, GitBranch,
  ArrowDown, CheckCircle, AlertTriangle, TrendingUp,
  BarChart2, Activity, Box, Cpu, Sparkles, Shield,
  Bug, Wrench
} from 'lucide-react';

/* ─── Animated counter hook ─── */
function useCounter(end, duration = 2000, suffix = '', decimals = 0) {
  const [value, setValue] = useState(0);
  const ref = useRef(null);
  const triggered = useRef(false);

  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting && !triggered.current) {
          triggered.current = true;
          const start = 0;
          const startTime = performance.now();
          const step = (now) => {
            const elapsed = now - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            setValue(start + (end - start) * eased);
            if (progress < 1) requestAnimationFrame(step);
          };
          requestAnimationFrame(step);
        }
      },
      { threshold: 0.3 }
    );
    if (ref.current) observer.observe(ref.current);
    return () => observer.disconnect();
  }, [end, duration]);

  return {
    ref,
    display: value.toFixed(decimals) + suffix,
  };
}

/* ─── Fade-in-on-scroll wrapper ─── */
function RevealSection({ children, className = '', delay = 0 }) {
  const ref = useRef(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) setVisible(true);
      },
      { threshold: 0.15 }
    );
    if (ref.current) observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      ref={ref}
      className={`wf-reveal ${visible ? 'wf-visible' : ''} ${className}`}
      style={{ transitionDelay: `${delay}ms` }}
    >
      {children}
    </div>
  );
}

/* ─── Metric Card with counter ─── */
function MetricCounter({ label, value, suffix = '%', decimals = 2, color = '#58a6ff', icon: Icon }) {
  const counter = useCounter(value, 1800, suffix, decimals);
  return (
    <div className="wf-metric-card" ref={counter.ref}>
      <div className="wf-metric-icon" style={{ background: `${color}18` }}>
        {Icon && <Icon size={20} color={color} />}
      </div>
      <div className="wf-metric-value" style={{ color }}>{counter.display}</div>
      <div className="wf-metric-label">{label}</div>
    </div>
  );
}

/* ─── Flow step ─── */
function FlowStep({ icon: Icon, color, title, description, isLast = false }) {
  return (
    <>
      <div className="wf-flow-step">
        <div className="wf-flow-dot" style={{ background: `${color}25`, borderColor: color }}>
          <Icon size={20} color={color} />
        </div>
        <div className="wf-flow-content">
          <h4>{title}</h4>
          <p>{description}</p>
        </div>
      </div>
      {!isLast && (
        <div className="wf-flow-connector">
          <div className="wf-flow-line" style={{ background: `linear-gradient(to bottom, ${color}40, transparent)` }} />
        </div>
      )}
    </>
  );
}

/* ─── Cluster Visualization ─── */
function ClusterDemo({ label1, label2, clusterName }) {
  return (
    <div className="wf-cluster-card">
      <div className="wf-cluster-nodes">
        <span className="wf-cluster-node wf-node-a">{label1}</span>
        <span className="wf-cluster-center">{clusterName}</span>
        <span className="wf-cluster-node wf-node-b">{label2}</span>
      </div>
      <div className="wf-cluster-orbit" />
    </div>
  );
}

/* ─── Bug fix card ─── */
function BugFixCard({ title, before, after, icon: Icon, color }) {
  return (
    <div className="wf-bugfix-card">
      <div className="wf-bugfix-header">
        <div className="wf-bugfix-icon" style={{ background: `${color}18` }}>
          <Icon size={18} color={color} />
        </div>
        <h4>{title}</h4>
      </div>
      <div className="wf-bugfix-values">
        <div className="wf-bugfix-before">
          <span className="wf-bugfix-label">Before</span>
          <span className="wf-bugfix-val">{before}</span>
        </div>
        <ArrowDown size={16} className="wf-bugfix-arrow" />
        <div className="wf-bugfix-after">
          <span className="wf-bugfix-label">After</span>
          <span className="wf-bugfix-val">{after}</span>
        </div>
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════════════════ */
/*                  MAIN COMPONENT                       */
/* ══════════════════════════════════════════════════════ */
const WorkflowView = () => {

  const keywords = [
    { text: 'Self-Supervised Learning', color: '#58a6ff' },
    { text: 'Contrastive Learning', color: '#bc8cff' },
    { text: 'Representation Learning', color: '#3fb950' },
    { text: 'Semantic Retrieval', color: '#f0883e' },
    { text: 'Transfer Learning', color: '#f778ba' },
    { text: 'Latent Space Analysis', color: '#79c0ff' },
    { text: 'Clustering', color: '#d29922' },
    { text: 'Feature Embeddings', color: '#56d364' },
  ];

  return (
    <div className="wf-container">

      {/* ── HERO ── */}
      <section className="wf-hero">
        <div className="wf-hero-glow" />
        <RevealSection>
          <span className="wf-badge">SimCLR Framework</span>
          <h1 className="wf-hero-title">
            Learning Visual Representations
            <span className="wf-gradient-text"> Without Labels</span>
          </h1>
          <p className="wf-hero-subtitle">
            Traditional machine learning depends heavily on labeled data, which is expensive and
            time-consuming to collect. This project explores <strong>Self-Supervised Learning</strong>,
            where a model learns meaningful visual representations directly from unlabeled images.
          </p>
        </RevealSection>

        <RevealSection delay={200}>
          <div className="wf-keyword-cloud">
            {keywords.map((kw, i) => (
              <span
                key={i}
                className="wf-keyword-tag"
                style={{
                  borderColor: `${kw.color}50`,
                  color: kw.color,
                  background: `${kw.color}0d`,
                  animationDelay: `${i * 0.12}s`
                }}
              >
                <Sparkles size={12} /> {kw.text}
              </span>
            ))}
          </div>
        </RevealSection>
      </section>

      {/* ── HOW IT WORKS — PIPELINE ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <Cpu size={24} /> How It Works
          </h2>
          <p className="wf-section-desc">
            The SimCLR pipeline transforms raw images into semantically meaningful embeddings
            through a contrastive learning process.
          </p>
        </RevealSection>

        <RevealSection delay={150}>
          <div className="wf-pipeline">
            <FlowStep
              icon={Eye}
              color="#58a6ff"
              title="Input Image"
              description="Raw unlabeled images from the ROD dataset are fed into the pipeline."
            />
            <FlowStep
              icon={Layers}
              color="#bc8cff"
              title="Data Augmentation"
              description="Each image is transformed with random crops, color jitter, and Gaussian blur to create diversity."
            />
            <FlowStep
              icon={GitBranch}
              color="#f0883e"
              title="Two Different Views"
              description="Two distinct augmented versions of the same image are generated — the positive pair."
            />
            <FlowStep
              icon={Cpu}
              color="#3fb950"
              title="Shared Encoder (ResNet-50)"
              description="Both views pass through the same backbone encoder, producing 2048-dimensional feature vectors."
            />
            <FlowStep
              icon={Activity}
              color="#d29922"
              title="Feature Embeddings"
              description="A projection head maps features to a 128-d space where the contrastive loss is computed."
            />
            <FlowStep
              icon={Zap}
              color="#f778ba"
              title="Contrastive Learning (NT-Xent)"
              description="The loss pulls positive pairs together and pushes negative pairs apart in embedding space."
            />
            <FlowStep
              icon={Target}
              color="#56d364"
              title="Semantic Representation Space"
              description="After training, the encoder produces embeddings where visually similar objects cluster together."
              isLast
            />
          </div>
        </RevealSection>
      </section>

      {/* ── KEY IDEA ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <Sparkles size={24} /> Key Idea
          </h2>
        </RevealSection>

        <div className="wf-idea-grid">
          <RevealSection delay={0}>
            <div className="wf-idea-card wf-idea-attract">
              <div className="wf-idea-icon" style={{ background: 'rgba(63, 185, 80, 0.12)' }}>
                <TrendingUp size={28} color="#3fb950" />
              </div>
              <h3>Attract</h3>
              <p>Different views of the <strong>same image</strong> should be close together in embedding space.</p>
            </div>
          </RevealSection>
          <RevealSection delay={100}>
            <div className="wf-idea-card wf-idea-repel">
              <div className="wf-idea-icon" style={{ background: 'rgba(248, 81, 73, 0.12)' }}>
                <Shield size={28} color="#f85149" />
              </div>
              <h3>Repel</h3>
              <p><strong>Different images</strong> should be pushed far apart, creating separation in the latent space.</p>
            </div>
          </RevealSection>
          <RevealSection delay={200}>
            <div className="wf-idea-card wf-idea-cluster">
              <div className="wf-idea-icon" style={{ background: 'rgba(188, 140, 255, 0.12)' }}>
                <Box size={28} color="#bc8cff" />
              </div>
              <h3>Cluster</h3>
              <p>Similar objects <strong>naturally form clusters</strong>, organizing the space semantically without labels.</p>
            </div>
          </RevealSection>
        </div>
      </section>

      {/* ── SEMANTIC UNDERSTANDING ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <Eye size={24} /> What The Model Learned
          </h2>
          <p className="wf-section-desc">
            The learned embedding space organizes images according to their visual meaning.
            Instead of memorizing labels, the model learns visual concepts.
          </p>
        </RevealSection>

        <div className="wf-cluster-grid">
          <RevealSection delay={0}>
            <ClusterDemo
              label1="Traffic Barrel"
              label2="Construction Signs"
              clusterName="Road Safety"
            />
          </RevealSection>
          <RevealSection delay={150}>
            <ClusterDemo
              label1="Fire Hydrant"
              label2="Water Infrastructure"
              clusterName="Utilities"
            />
          </RevealSection>
        </div>
      </section>

      {/* ── TRANSFER LEARNING METRICS ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <BarChart2 size={24} /> Representation Quality
          </h2>
          <p className="wf-section-desc">
            The learned features transfer effectively to downstream tasks, demonstrating
            meaningful and reusable representations.
          </p>
        </RevealSection>

        <RevealSection delay={100}>
          <div className="wf-metrics-row">
            <MetricCounter label="Linear Probe" value={85.11} suffix="%" decimals={2} color="#58a6ff" icon={BarChart2} />
            <MetricCounter label="k-NN Accuracy" value={77.34} suffix="%" decimals={2} color="#bc8cff" icon={Activity} />
            <MetricCounter label="Recall@1" value={81.83} suffix="%" decimals={2} color="#3fb950" icon={Search} />
            <MetricCounter label="Recall@5" value={90.89} suffix="%" decimals={2} color="#f0883e" icon={Search} />
            <MetricCounter label="Recall@10" value={93.90} suffix="%" decimals={2} color="#f778ba" icon={Search} />
            <MetricCounter label="mAP" value={24.73} suffix="%" decimals={2} color="#d29922" icon={Target} />
            <MetricCounter label="NMI" value={0.421} suffix="" decimals={3} color="#79c0ff" icon={Layers} />
            <MetricCounter label="ARI" value={0.227} suffix="" decimals={3} color="#56d364" icon={Box} />
          </div>
        </RevealSection>
      </section>

      {/* ── RETRIEVAL ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <Search size={24} /> Semantic Image Retrieval
          </h2>
          <p className="wf-section-desc">
            The embedding space supports semantic image retrieval — given a query image,
            the system finds the most visually similar images from the dataset.
          </p>
        </RevealSection>

        <RevealSection delay={100}>
          <div className="wf-retrieval-flow">
            <div className="wf-retrieval-step">
              <div className="wf-ret-icon" style={{ background: 'rgba(88,166,255,0.12)' }}>
                <Eye size={24} color="#58a6ff" />
              </div>
              <span>Query Image</span>
            </div>
            <div className="wf-ret-arrow">→</div>
            <div className="wf-retrieval-step">
              <div className="wf-ret-icon" style={{ background: 'rgba(188,140,255,0.12)' }}>
                <Search size={24} color="#bc8cff" />
              </div>
              <span>Embedding Space</span>
            </div>
            <div className="wf-ret-arrow">→</div>
            <div className="wf-retrieval-step">
              <div className="wf-ret-icon" style={{ background: 'rgba(63,185,80,0.12)' }}>
                <CheckCircle size={24} color="#3fb950" />
              </div>
              <span>Similar Images</span>
            </div>
          </div>
        </RevealSection>
      </section>

      {/* ── LATENT SPACE ANALYSIS ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <Activity size={24} /> Latent Space Analysis
          </h2>
          <p className="wf-section-desc">
            The learned feature space was analyzed using geometry-based metrics.
          </p>
        </RevealSection>

        <RevealSection delay={100}>
          <div className="wf-findings-grid">
            {[
              { text: 'No dead dimensions', icon: CheckCircle, color: '#3fb950' },
              { text: 'Strong semantic consistency', icon: CheckCircle, color: '#3fb950' },
              { text: 'High alignment between augmented views', icon: CheckCircle, color: '#3fb950' },
              { text: 'Effective feature utilization', icon: CheckCircle, color: '#3fb950' },
            ].map((f, i) => (
              <div key={i} className="wf-finding-item">
                <f.icon size={20} color={f.color} />
                <span>{f.text}</span>
              </div>
            ))}
          </div>
          <p className="wf-section-note">
            The model exhibits moderate anisotropy, a common characteristic of contrastive learning systems.
          </p>
        </RevealSection>
      </section>

      {/* ── CHALLENGES SOLVED ── */}
      <section className="wf-section">
        <RevealSection>
          <h2 className="wf-section-title">
            <AlertTriangle size={24} /> Challenges Solved
          </h2>
          <p className="wf-section-desc">
            During evaluation, two critical issues were identified and corrected to ensure
            all reported metrics accurately reflected model performance.
          </p>
        </RevealSection>

        <div className="wf-bugfix-grid">
          <RevealSection delay={0}>
            <BugFixCard
              title="Retrieval mAP Bug"
              before="0.0091"
              after="0.2473"
              icon={Bug}
              color="#f0883e"
            />
          </RevealSection>
          <RevealSection delay={150}>
            <BugFixCard
              title="Dead Dimension Bug"
              before="2048"
              after="0"
              icon={Wrench}
              color="#bc8cff"
            />
          </RevealSection>
        </div>
      </section>

      {/* ── KEY TAKEAWAY ── */}
      <section className="wf-section wf-takeaway-section">
        <RevealSection>
          <div className="wf-takeaway">
            <div className="wf-takeaway-glow" />
            <Sparkles size={32} color="#d29922" />
            <h2>Key Takeaway</h2>
            <p>
              This project successfully demonstrates that <strong>powerful visual representations
              can be learned without labels</strong>. Through self-supervised contrastive learning,
              the model learned transferable, semantically meaningful embeddings that support
              classification, clustering, retrieval, and downstream learning tasks.
            </p>
          </div>
        </RevealSection>
      </section>

    </div>
  );
};

export default WorkflowView;
